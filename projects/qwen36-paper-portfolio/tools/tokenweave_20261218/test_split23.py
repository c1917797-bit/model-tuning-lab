"""CPU contracts for VTC output placement plus ordered TASO input slices."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import indent
from types import ModuleType
import unittest
from unittest.mock import patch

import torch

import split23
import test_vtc22 as initial
import test_vtc22b as groups


PREFIX='''# Use an actual strided projection, with unused trailing rows.
packed=torch.arange(80,dtype=torch.float32).reshape(8,10).to(torch.bfloat16)
mixed_qkv=packed[:6,:6]
g=torch.arange(8*8,dtype=torch.float32).reshape(1,8,8)
beta=g.to(torch.bfloat16)
if spec_sequence_masks is not None:
    mixed_qkv_spec = mixed_qkv.index_select(0, spec_token_indx)
    mixed_qkv_non_spec = mixed_qkv.index_select(0, non_spec_token_indx)
# Simulate a potentially destructive convolution, once.
self.conv_calls=getattr(self,"conv_calls",0)+1
assert self.conv_calls==1
mixed_qkv_spec.zero_()
mixed_qkv_non_spec.zero_()
assert torch.equal(packed,torch.arange(80,dtype=torch.float32).reshape(8,10).to(torch.bfloat16))
if spec_sequence_masks is not None:
    g_spec = g.index_select(1, spec_token_indx)
    beta_spec = beta.index_select(1, spec_token_indx)
    g_non_spec = g.index_select(1, non_spec_token_indx)
    beta_non_spec = beta.index_select(1, non_spec_token_indx)
for x,z in ((g,g_spec),(beta,beta_spec)):
    assert torch.equal(z,x.index_select(1,spec_token_indx))
for x,z in ((g,g_non_spec),(beta,beta_non_spec)):
    assert torch.equal(z,x.index_select(1,non_spec_token_indx))
'''
ANCHOR="        if spec_sequence_masks is not None and core_attn_out_non_spec is not None:"
SRC=initial.SRC.replace(ANCHOR,indent(PREFIX,"        ")+ANCHOR)


def load():
    mod=ModuleType("split23_runtime")
    exec(compile(split23.render(),"<runtime>","exec"),vars(mod))
    return mod


class Split(unittest.TestCase):
    def setUp(self):
        self.v=load()

    def run_group(self,mode,verify=True,source=SRC):
        with patch.object(groups,"v",self.v),patch.object(groups,"SRC",source),torch.inference_mode():
            return groups.Groups().run_case(mode,verify)

    def test_exact_runtime(self):
        with TemporaryDirectory() as d:
            folder=Path(d)/"out"
            built=split23.deploy(folder,True)
            self.assertEqual(split23.deploy(folder,False),built)
            self.assertFalse(built["device_evidence"])
            self.assertEqual(built["module_sha256"],sha256(split23.render()).hexdigest())
            with self.assertRaises(FileExistsError):
                split23.deploy(folder,True)
            (folder/"vtc22.py").write_bytes(b"")
            with self.assertRaisesRegex(ValueError,"module drift"):
                split23.deploy(folder,False)

    def test_offline_core_defers_torch_annotation_only_in_preflight(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            src=SRC.replace("self, meta, core_attn_out,",
                            "self, meta: AttentionMetadata, core_attn_out: torch.Tensor,")
            (root/"gdn.py").write_text(src,encoding="utf-8")
            original=split23.render()
            payload=original.replace(self.v.PINS["gdn.py"].encode(),
                sha256((root/"gdn.py").read_bytes()).hexdigest().encode())
            with patch.object(split23,"render",return_value=payload):
                result=split23.deploy(root/"out",True,root)
            self.assertTrue(result["ops_compiled"])

    def test_groups_full_donor_and_receiver(self):
        for mode in ("normal","reverse","single_live"):
            for verify in (True,False):
                with self.subTest(mode=mode,verify=verify):
                    row,reads=self.run_group(mode,verify)
                    self.assertEqual(reads,[6 if mode=="single_live" else 12])
                    self.assertEqual(row["hits"],list(self.v.LAYERS))
                    self.assertEqual(row["split23"],dict(
                        layers=list(self.v.LAYERS),parts=288,views=96,copies=192,
                        view_counts=[2]*48,checked=288 if verify else 0,
                        failed=[],fallback={}))

    def test_native_fallback_not_counted(self):
        row,_=self.run_group("missing")
        self.assertEqual(row["split23"]["fallback"],{"no_builder":48})
        self.assertEqual(row["split23"]["checked"],0)
        self.assertFalse(row["split23"]["layers"])
        row,_=self.run_group("unsorted")
        self.assertEqual(row["split23"]["fallback"],{"layout":24})
        self.assertEqual(row["split23"]["parts"],24*6)
        self.assertEqual(row["split23"]["views"],24*2)
        isolated=SRC.replace("mixed_qkv=packed[:6,:6]","mixed_qkv=packed[:6,:6:2]")
        row,_=self.run_group("normal",source=isolated)
        self.assertEqual(row["split23"]["fallback"],{"split_abi":48})
        self.assertEqual(len(row["hits"]),48)
        self.assertEqual(row["split23"]["checked"],0)

    def test_invalid_assignments_never_compiled(self):
        for source in (initial.SRC,SRC.replace("g.index_select(1, spec_token_indx)",
                                               "g.index_select(1, non_spec_token_indx)"),
                       SRC.replace("mixed_qkv_spec = mixed_qkv.index_select(0,",
                                   "mixed_qkv_spec = mixed_qkv.index_select(1,")):
            with self.assertRaisesRegex(RuntimeError,"split assignments"):
                self.v.compile_core(source,"fixture",{"torch":torch})

    def test_gate_mutation_and_nonfinite_are_fatal(self):
        for source in (SRC.replace(ANCHOR,"        g_spec.add_(1)\n"+ANCHOR),
                       SRC.replace("beta=g.to(torch.bfloat16)",
                                   "g[0,0,1]=float('inf')\n        beta=g.to(torch.bfloat16)")):
            with self.assertRaisesRegex(RuntimeError,"split mismatch"):
                self.run_group("normal",source=source)

    def test_nonzero_storage_offset_and_strided_inputs(self):
        m=initial.metadata()
        a,b=self.v.indices(m)
        frame=dict(invalid=False,split_layers=[],split_views=[],split_skip={},split_checks=[])
        plan=(m,a,b,2,4,(0,2),(self.v.stamp(a),self.v.stamp(b)))
        move=self.v.Merge(torch,plan,True,frame)
        packed=torch.arange(8*8,dtype=torch.float32).reshape(8,8)
        inputs=(packed[:6],packed[2:].unsqueeze(0),packed[:6,:4].unsqueeze(0))
        for kind,x in enumerate(inputs):
            pair=move.split(x,kind,a,b)
            for part,index in zip(pair,(a,b)):
                ref=x.index_select(int(kind>0),index)
                self.assertEqual(part.stride(),ref.stride())
                self.assertEqual(part.storage_offset(),0)
                self.assertNotEqual(part.untyped_storage().data_ptr(),x.untyped_storage().data_ptr())
                self.assertTrue(torch.equal(part,ref))
        move.complete_split(0)
        self.assertEqual(frame["split_views"],[0])
        self.assertTrue(all(frame["split_checks"]))

    def test_index_changed_between_split_calls(self):
        m=initial.metadata()
        a,b=self.v.indices(m)
        plan=(m,a,b,2,4,(0,2),(self.v.stamp(a),self.v.stamp(b)))
        move=self.v.Merge(torch,plan,False,dict(invalid=False))
        move.split(torch.arange(48,dtype=torch.float32).view(6,8),0,a,b)
        a.zero_()
        with self.assertRaisesRegex(RuntimeError,"partial execution"):
            move.split(torch.ones(1,6,8),1,a,b)

    def test_branch_exception_no_replay(self):
        with patch.object(groups,"v",self.v),patch.object(groups,"SRC",SRC):
            groups.Groups().run_case("raise",True)


if __name__=="__main__":
    unittest.main()
