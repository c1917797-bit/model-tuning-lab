"""Synthetic CPU controls, never NPU results."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType,SimpleNamespace as NS
import unittest
from unittest.mock import patch
import weakref

import gatecheck29 as g
import open28
import tw_capture
try:
    import torch
except ImportError:
    torch=None


def site():
    m=ModuleType("mock_site")
    exec(g.render(open28.render("1"*64)),vars(m))
    return m


def report(inputs,positions):
    return dict(errors=[],context=dict(mode="NONE",capturing=False,descriptor=None),
                stream_capture=False,device=dict(tokens=inputs,positions=[positions]*3),
                lengths=g.LENGTHS,width=13,padded=25,input_shape=[25],position_shape=[3,25],
                wrapper=[],fx_functions=63,projections=[],observed29=list(range(63)),post_forward29=True,
                gate29=[dict(layer=i,height=25,weight_formats=[29,2],dtype="bfloat16",
                             input_unchanged=True,op="default",input="a"*64,nz="b"*64,nd="b"*64,
                             counts=[0]*25,first=None) for i in range(63)])


class Audit(unittest.TestCase):
    def test_render_scope(self):
        m=site()
        m._dispatch26={"n":1}
        self.assertIsNone(m._take26(823))
        self.assertEqual(m._take26(824),{"n":1})
        self.assertIsNone(m._take26(824))
        with self.assertRaisesRegex(ValueError,"NZ"):
            g.render(open28.f.render("1"*64))

    def test_bad_evidence(self):
        x,y=["1"*64]*25,["2"*64]*25
        self.assertTrue(g.verify(report(x,y),x,y)["exact"])
        self.assertFalse(g.verify(None,x,y)["complete"])
        for change in (lambda r:r["gate29"].pop(),
                       lambda r:r["observed29"].reverse(),
                       lambda r:r["gate29"][0].update(layer=3),
                       lambda r:r["gate29"][1].update(nd="f"*64),
                       lambda r:r["gate29"][2].update(weight_formats=[2,2]),
                       lambda r:r["gate29"][2].update(input_unchanged=False),
                       lambda r:r["gate29"][3].update(first=[1,4]),
                       lambda r:r["context"].update(mode="FULL"),
                       lambda r:r["device"].update(tokens=y),
                       lambda r:r.update(post_forward29=False),
                       lambda r:r.update(stream_capture=True)):
            r=report(x,y)
            change(r)
            self.assertFalse(g.verify(r,x,y)["complete"])

    def test_audit_cannot_ignore_probe(self):
        for observed,exact in ((False,False),(True,False),(True,True)):
            item=dict(ordered_exact=True,extra=dict(probe=dict(complete=observed,exact=exact)))
            with patch.object(g.split,"audit",return_value=item):
                got=g.checked_audit(None,None)
                self.assertTrue(got["reference_exact"])
                self.assertEqual(got["ordered_exact"],observed and exact)

    def test_extract_full_rank_and_first_difference(self):
        h=g.d.OBS.token_hash
        prompts=[[i] for i in range(34)]
        ctx=NS(arm="A",prompts=prompts,prompt=h([22]),binding=dict(pack_applied=True))
        arm=dict(rows=[dict(ids=[i]*512) for i in range(34)],summary=dict(trace_sha256={}))
        order=list(range(11))+[22,12]
        frame=dict(rows=[[h([i]),a,n,n-1] for i,a,n in zip(order,g.STARTS,g.LENGTHS)],
                   results=[[n,True,None,None,h([i]) if n==2 else None] for i,n in zip(order,g.LENGTHS)],
                   trace26=dict(previous=505))
        expected=g.d.device_expected(frame,{h(p):i for i,p in enumerate(prompts)},arm["rows"])
        rows=[None]*512
        rows[505:507]=[dict(position=506+i,step=824,slot=11,flat=22+i) for i in range(2)]
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name)/"Aobs"/"q38_observe"
            folder.mkdir(parents=True)
            def write(rank,rec):
                path=folder/f"sample-{rank}.jsonl"
                frames=[dict(rank=rank,step=i,rows=[],results=[],gatecheck29=None) for i in range(1,825)]
                frames[-1].update(frame,gatecheck29=rec)
                raw=b"{}\n"+b"\n".join(json.dumps(x).encode() for x in frames)
                path.write_bytes(raw)
                arm["summary"]["trace_sha256"][path.name]=g.w.sha(raw)
            for r in range(4):
                write(r,report(*expected))
            original=g.extract(ctx,Path(name),arm,rows)
            self.assertTrue(original["exact"])
            self.assertEqual(original["compared_scalars"],252*25*8704)
            for rank in (0,3):
                rec=report(*expected)
                v=rec["gate29"][10-rank]
                v.update(nd="d"*64,first=[22,17])
                v["counts"][22]=1
                write(rank,rec)
            fail=g.extract(ctx,Path(name),arm,rows)
            self.assertTrue(fail["complete"])
            self.assertFalse(fail["exact"])
            self.assertEqual(fail["first_difference"],dict(layer=7,rank=3,row=22,column=17))
            self.assertEqual(fail["target_differences"],[2,0])
            write(2,None)
            self.assertFalse(g.extract(ctx,Path(name),arm,rows)["complete"])


@unittest.skipIf(torch is None,"CPU torch unavailable")
class Gate(unittest.TestCase):
    def setUp(self):
        m=site()
        m._GATE29=(8,4)
        self.m=m
        self.layers=[NS(mlp=NS(gate_up_proj=NS(weight=torch.ones(8,4,dtype=torch.bfloat16))))
                     for i in range(64)]
        self.nz={item.mlp.gate_up_proj.weight.data_ptr() for item in self.layers[:-1]}
        self.weights=[]
        def cast(x,fmt):
            self.assertEqual(fmt,2)
            self.assertTrue(all(v() is None for v in self.weights))
            value=x.clone()
            self.weights.append(weakref.ref(value))
            return value
        npu=NS(npu_format_cast=cast,get_npu_format=lambda x:29 if x.data_ptr() in self.nz else 2)
        self.calls=[]
        self.drift=False
        def gemm(x,w,bias=None):
            phase="nz" if w.data_ptr() in self.nz else "nd"
            self.calls.append(phase)
            y=(x.float()@w.float().T).bfloat16()
            if self.drift and phase=="nd":
                y[22,3]=-0.0
            return y
        gemm.default=gemm
        t=tw_capture.View(torch,npu=NS(current_stream=lambda:3,current_device=lambda:0),
                          device=lambda *a:torch.device("cpu"),ops=NS(vllm=NS(unquantized_gemm=gemm)))
        self.r=dict(errors=[],padded=25)
        runner=NS(model=NS(model=NS(layers=self.layers)))
        with patch.dict(sys.modules,{"torch_npu":npu}):
            self.probe=m._Projections26(t,runner,self.r,"tp")
        self.gemm=gemm

    def test_exact_or_signed_zero(self):
        self._check(False)

    def test_signed_zero(self):
        self._check(True)

    def _check(self,drift):
        self.drift=drift
        for layer in self.layers[:-1]:
            x=torch.zeros(25,4,dtype=torch.bfloat16)
            y=self.probe.gemm(self.gemm,x,layer.mlp.gate_up_proj.weight,None)
            self.assertEqual(y[22,3].view(torch.int16).item(),0)
            x.fill_(1)
            y.fill_(2)
        self.assertEqual(self.calls,["nz"]*63)
        self.assertFalse(self.weights)
        self.probe.finish()
        self.assertEqual(self.calls,["nz"]*63+["nd"]*63)
        self.assertTrue(all(v() is None for v in self.weights))
        self.assertEqual(self.r["errors"],[])
        self.assertTrue(all(v["first"]==([22,3] if drift else None) for v in self.r["gate29"]))

    def test_missing_fused_or_reordered(self):
        self.probe.gemm(self.gemm,torch.zeros(25,4,dtype=torch.bfloat16),
                        self.layers[1].mlp.gate_up_proj.weight)
        self.assertEqual(self.calls,["nz"])
        self.assertTrue(self.r["errors"])
        with self.assertRaises(Exception):
            self.probe.finish()
        self.assertFalse(self.weights)

    def test_real_op_failure_never_retried(self):
        seen=[]
        def fail(*args):
            seen.append(1)
            raise RuntimeError("native error")
        with self.assertRaisesRegex(RuntimeError,"native error"):
            self.probe.gemm(fail,torch.zeros(25,4,dtype=torch.bfloat16),
                            self.layers[0].mlp.gate_up_proj.weight)
        self.assertEqual(seen,[1])


if __name__=="__main__":
    unittest.main()
