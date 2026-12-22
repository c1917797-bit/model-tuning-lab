"""Interleave observer unit controls on synthetic CPU tensors. No NPU result."""
import json
from pathlib import Path
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import interleave30 as x
import open28
import q32free27
try:
    import torch as t
except ImportError:
    t=None

ERRORS=(ValueError, AssertionError, RuntimeError)


def site():
    m=ModuleType("interleave_test")
    exec(x.render(open28.render("1"*64)),m.__dict__)
    return m


def memory(physical=128, reserved=1500, allocated=200, split=64):
    m=x.MIB
    return NS(current_device=lambda:3,current_stream=lambda:1,
              mem_get_info=lambda device:(physical*m,32768*m),
              memory_reserved=lambda device:reserved*m,memory_allocated=lambda device:allocated*m,
              memory_stats=lambda device:{"inactive_split_bytes.all.current":split*m})


class Metadata(unittest.TestCase):
    def test_composed_plan(self):
        for source in (open28,q32free27):
            b=x.render(source.render("1"*64))
            self.assertEqual(b.count(b"for i in (3,7,43):"),1)
            for s in (b'cells["serial"].cell_contents!=823',b"physical(3)!=5",
                      b"torch.distributed.get_rank()!=3",b"torch.npu.current_device()!=3"):
                self.assertIn(s,b)
        self.assertEqual(site()._KV30,x.LENGTHS)

    def test_shared_tail_and_page_bounds(self):
        fn=site()._mapping30
        ids,rows,table=fn([[4,2,5],[4,2,3]],[129,256],5)
        self.assertEqual((ids,rows,table),([2,4],[128,128],[[1,0,0],[1,0,0]]))
        for bad in ([2,2],[4,-1],[4,5],[2]):
            with self.assertRaises(ValueError):
                fn([bad],[129],5)

    def test_noncommuting_involutions(self):
        f=site()
        for n in (1,2,3,259,260,261,3379,3380):
            source=list(range(2*n))
            pairs=f._swap_plan30(n)
            for step in pairs:
                self.assertEqual(len({i for pair in step for i in pair}),2*len(step))
                for i,j in step:
                    source[i],source[j]=source[j],source[i]
            self.assertEqual(source,list(range(0,n*2,2))+list(range(1,n*2,2)))
            for step in reversed(pairs):
                for i,j in step:
                    source[i],source[j]=source[j],source[i]
            self.assertEqual(source,list(range(2*n)))

    def test_caching_and_fragmentation(self):
        m=site()
        record={}
        m._budget30(NS(npu=memory()),None,record)
        self.assertEqual(record["whole"],1236*x.MIB)
        for npu in (memory(split=850),memory(physical=1,reserved=220)):
            with self.assertRaisesRegex(ValueError,"insufficient"):
                m._budget30(NS(npu=npu),None,{})
        npu=memory()
        npu.memory_snapshot=lambda:[dict(device=3,total_size=380*x.MIB,blocks=[
            dict(size=360*x.MIB,state="inactive"),dict(size=20*x.MIB,state="active_allocated")])]
        with self.assertRaisesRegex(ValueError,"insufficient"):
            m._budget30(NS(npu=npu),None,{})

    def test_missing_receipt_fails_closed(self):
        self.assertFalse(x.validate_entry(dict(complete=False,error="insufficient")))
        with self.assertRaises(ERRORS):
            x.validate_entry(dict(complete=False,error=""))

    def test_audit_rejection(self):
        d=x.parent.d
        ctx=NS(prompt=d.OBS.token_hash([22]),prompts=[[i] for i in range(34)],
               arm="A",rendered={"tw_observe.py":"3"*64})
        rows=[None]*512
        rows[505]=dict(position=506,step=824,slot=11,flat=22)
        arm=dict(summary=dict(trace_sha256={}))
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name)/"Aobs"/"q38_observe"
            folder.mkdir(parents=True)
            for i in range(4):
                path=folder/f"sample-{i}.jsonl"
                hdr=dict(rank=i,logical=i,physical=i+2,source="3"*64)
                records=[dict(rows=[],workspace29=None,step=j,rank=i) for j in range(1,825)]
                records[-1]["rows"]=[[ctx.prompt if j==11 else "x",v,1+(j<12),int(j<12)]
                                      for j,v in enumerate(x.STARTS)]
                if i==3:
                    records[-1]["workspace29"]=dict(layout="TND",page=128,q=x.parent.QLENS,
                        kv=x.LENGTHS,mode="NONE",capturing=False,draft=False,
                        calls=[dict(layer=z,complete=False,error="low") for z in x.LAYERS])
                raw=b"\n".join(json.dumps(y).encode() for y in [hdr,*records])
                path.write_bytes(raw)
                arm["summary"]["trace_sha256"][path.name]=x.parent.w.sha(raw)
            out=x.extract(ctx,Path(name),arm,rows)
            self.assertFalse(out["complete"] or out["exact"])
            path.write_bytes(raw+b"\n")
            with self.assertRaises(ERRORS):
                x.extract(ctx,Path(name),arm,rows)


@unittest.skipIf(t is None,"CPU torch unavailable")
class Dispatch(unittest.TestCase):
    def setUp(self):
        orig=t.get_num_threads()
        t.set_num_threads(1)
        self.addCleanup(t.set_num_threads,orig)
        self.m=site()
        self.q=t.zeros((25,6,256),dtype=t.bfloat16)
        self.original=(self.q.clone(),t.empty(1))
        self.raw=t.empty((262,2,128,256),dtype=t.bfloat16)
        self.raw[:,0].fill_(3)
        self.raw[:,1].fill_(4)
        self.table=t.arange(1,261,dtype=t.int32).repeat(13,1)
        self.table=t.cat((self.table,t.full((4,260),-1,dtype=t.int32)),0)
        self.kw=dict(query=self.q,key=self.raw[:,0],value=self.raw[:,1],
                     atten_mask=t.zeros(2048,2048,dtype=t.bool),block_table=self.table,
                     num_heads=6,num_key_value_heads=1,scale=0.0625,input_layout="TND",sparse_mode=3,
                     block_size=128,actual_seq_lengths=x.parent.QLENS,actual_seq_lengths_kv=x.LENGTHS)
        self.calls=[]
        test=self

        class Operator:
            def __call__(self,**kw):
                test.calls.append("native")
                test.assertIs(kw["key"],test.kw["key"])
                return test.original

            def out(self,workspace,out,**kw):
                test.assertFalse(workspace.any())
                test.assertEqual(len(kw["block_table"]),13)
                test.calls.append(kw["key"].stride(0))
                test.assertEqual(kw["block_table"][0].tolist(),list(range(260)))
                test.assertTrue((kw["key"][-1,:127]==3).all())
                test.assertTrue((kw["value"][-1,:127]==4).all())
                test.assertEqual(int(kw["key"][-1,127].sum()),0)
                test.assertEqual(int(kw["value"][-1,127].sum()),0)
                test.assertNotEqual(kw["query"].data_ptr(),test.q.data_ptr())
                if test.calls[-1]==32768:
                    out[0][23,5,0]=-0.0
                return out
        self.tn=NS(npu_fused_infer_attention_score=Operator(),
                   _npu_fused_infer_attention_score_get_max_workspace=lambda **kw:t.ones(11))

    def execute(self,npu):
        record=dict(calls=[])
        with patch.object(t,"npu",npu,create=True):
            result=self.m._out_ws29(t,self.tn,self.kw,3,record)
        self.assertIs(result,self.original)
        self.assertTrue((self.raw[:,0]==3).all() and (self.raw[:,1]==4).all())
        self.assertFalse(self.original[0].view(t.int16).any())
        return record["calls"][0]

    def test_layout_and_signed_zero(self):
        entry=self.execute(memory())
        self.assertTrue(x.validate_entry(entry),entry)
        self.assertEqual(self.calls,["native",65536,32768,32768,65536])
        self.assertEqual(entry["diffs"]["native_B2"]["row23"],1)
        self.assertEqual(entry["diffs"]["A1_B1"]["row22"],0)
        self.assertEqual(entry["diffs"]["B1_B2"]["total"],0)
        self.assertEqual(entry["diffs"]["A1_A2"]["total"],0)
        versions=x.version_summary(entry)
        self.assertTrue(versions["all_readable"])
        self.assertFalse(versions["changed"])
        entry["private_versions"][2]["after"]["block_table"]+=1
        self.assertTrue(x.version_summary(entry)["changed"])
        entry["live_versions"][3]["key"]=None
        self.assertFalse(x.version_summary(entry)["all_readable"])
        entry["diffs"]["A1_B1"]["total"]=19
        with self.assertRaises(ERRORS):
            x.validate_entry(entry)

    def test_reject_low_memory(self):
        entry=self.execute(memory(split=850))
        self.assertEqual(self.calls,["native"])
        self.assertFalse(x.validate_entry(entry))

    def test_reject_invalid_live_page(self):
        self.table[9,15]=-1
        entry=self.execute(memory())
        self.assertEqual(self.calls,["native"])
        self.assertFalse(x.validate_entry(entry))

    def test_shadow_exception_preserves_real_return(self):
        self.tn._npu_fused_infer_attention_score_get_max_workspace=lambda **kw: self.raw
        entry=self.execute(memory())
        self.assertFalse(x.validate_entry(entry))
        self.assertEqual(self.calls,["native"])


if __name__=="__main__":
    unittest.main()
