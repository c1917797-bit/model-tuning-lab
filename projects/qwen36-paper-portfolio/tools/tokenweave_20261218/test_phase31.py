"""CPU-only, synthetic ABI checks. No device or model result."""
from contextlib import ExitStack
from copy import deepcopy
import sys
import textwrap
from types import ModuleType,SimpleNamespace as NS
import unittest
from unittest.mock import patch
import torch as t

import phase31 as p
import q32free27
import open28
import test_livepages30 as source

FAIL=(AssertionError,RuntimeError,ValueError)


class Phase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads=t.get_num_threads()
        t.set_num_threads(1)
        cls.addClassCleanup(t.set_num_threads,threads)
        source.Live.setUpClass()
        for parent in (q32free27,open28):
            body=p.render(parent.render("1"*64))
            assert body.count(b'kw["query"].device.index==rank')==1
            assert b'cells["serial"].cell_contents!=823' in body
            assert b'physical(rank)==rank+2' in body
            assert b"score_calls=2,returned_original=False" in body
            assert b'answer=op(**sub)' in body
            module=ModuleType("cpu_site")
            exec(body.replace(b'kw["query"].device.index==rank',b'kw["query"].device.type=="cpu"'),
                 module.__dict__)
            start=body.index(b"        def fia(*args,**kwargs):")
            end=body.index(b"        # The wrapper applies",start)
            exec(textwrap.dedent(body[start:end].decode()),module.__dict__)
        cls.site=module

    def setUp(self):
        self.src=dict(source.Live.kw)
        table=t.stack([t.arange(260,dtype=t.int32).roll(i) for i in range(13)])
        self.src["block_table"]=t.cat([table,t.full((2,260),-1,dtype=t.int32)])
        with t.inference_mode():
            q=t.arange(25,dtype=t.bfloat16)[:,None,None].repeat(1,6,256)
            q[22,4,0]=-0.
            self.src["query"]=q
            self.src["atten_mask"]=self.src["atten_mask"].clone()
        self.calls=[]
        self.parts=[]
        self.cells=[]
        self.report=dict(errors=[])
        self.behavior="ok"

        def fake(**kw):
            self.calls.append(kw)
            out=kw["query"].clone()
            if self.behavior=="mutation":
                kw["query"].add_(1)
            if self.behavior=="fail_tail" and len(self.calls)==2:
                raise RuntimeError("single row failure")
            if self.behavior=="reshape":
                return out[:2],None
            if self.behavior=="lse":
                return out,t.empty((len(out),6,1))
            self.parts.append(out)
            return out,None

        self.site.__dict__.update(t=t,thread=0,_thread26=lambda:0,op=fake,cells=self.cells,
                                  report=self.report,layer=3,self=NS(_layer_name=
                                  "language_model.model.layers.3.self_attn.attn"))
        stack=ExitStack()
        self.addCleanup(stack.close)
        npu=NS(current_stream=lambda:1,current_device=lambda:1,is_current_stream_capturing=lambda:False)
        stack.enter_context(patch.object(t,"npu",npu,create=True))
        stack.enter_context(patch.object(t.distributed,"get_rank",return_value=1))
        stack.enter_context(patch.object(t.distributed,"get_world_size",return_value=4))
        stack.enter_context(patch.dict(sys.modules,{"tw_capture":NS(physical=lambda n:n+2)}))

    def score(self):
        with t.inference_mode():
            return self.site.fia(**self.src)

    def test_two_real_calls(self):
        y,lse=self.score()
        self.assertIsNone(lse)
        self.assertEqual(self.report["errors"],[])
        self.assertEqual(len(self.calls),2)
        self.assertTrue(t.equal(y.view(t.int16),self.src["query"].view(t.int16)))
        self.assertEqual(len(self.cells),1)
        for kw,(_,a,b,start,end) in zip(self.calls,p.CUTS):
            self.assertEqual(tuple(kw["query"].shape),(end-start,6,256))
            self.assertEqual(kw["actual_seq_lengths"],[i-start for i in self.src["actual_seq_lengths"][a:b]])
            self.assertEqual(kw["actual_seq_lengths_kv"],self.src["actual_seq_lengths_kv"][a:b])
            self.assertEqual(kw["block_table"].data_ptr(),self.src["block_table"][a].data_ptr())
            self.assertEqual(kw["block_table"].shape[0],b-a)
            for k in ("key","value"):
                self.assertIs(kw[k],self.src[k])
            for k in ("query","atten_mask"):
                self.assertFalse(kw[k].is_inference())
                self.assertNotEqual(kw[k].data_ptr(),self.src[k].data_ptr())
            self.assertEqual({n:kw[n] for n in p.SCALARS},p.SCALARS)
        self.assertIs(self.calls[0]["atten_mask"],self.calls[1]["atten_mask"])
        cell=self.site._finish_kv29(t,self.cells[0])
        self.assertEqual(p.validate(cell),dict(unreadable=[],changed=[]))
        self.assertTrue(p.batch.prior.full.evidence(cell["logical_kv"])["stable"])
        data=cell["logical_kv"]["phase31"]
        self.assertEqual(data["calls"][1]["q_lengths"],[1])
        self.assertEqual(data["calls"][1]["kv_lengths"],[33279])
        self.assertEqual(data["calls"][0]["score"][22:],cell["score"])
        self.assertEqual(data["joined"],self.site._pair29(t,y))
        self.assertEqual(data["original_full_calls"],0)

    def test_tampering(self):
        self.score()
        original=self.site._finish_kv29(t,self.cells[0])
        for key in ("table","score","tail","query","offset","kv","mask","joined","calls"):
            cell=deepcopy(original)
            logical=cell["logical_kv"]
            rec=logical["phase31"]
            a,b=rec["calls"]
            if key=="table":
                b["tables"]=a["tables"][-1:]
            elif key=="score":
                a["score"][22]=b["score"][0]
            elif key=="tail":
                b["q_lengths"]=[25]
            elif key=="query":
                a["queries"].reverse()
            elif key=="offset":
                b["views"]["query"]["offset"]=0
            elif key=="kv":
                rec["post_inputs"][5]="0"*64
            elif key=="mask":
                logical["guard"]["before"]["atten_mask"]["actual"]=None
            elif key=="joined":
                rec["joined"].pop()
            else:
                rec["original_full_calls"]=1
            with self.subTest(key=key),self.assertRaises(FAIL):
                p.validate(cell)
        original["logical_kv"]["phase31"]["calls"][1]["versions"][1][4]+=1
        self.assertEqual(p.validate(original)["changed"],["block_table"])

    def test_bad_abi(self):
        self.src["softmax_lse_flag"]=True
        with self.assertRaises(FAIL):
            self.score()
        self.assertEqual(self.calls,[])

    def test_no_retry(self):
        self.behavior="fail_tail"
        with self.assertRaisesRegex(RuntimeError,"single row failure"):
            self.score()
        self.assertEqual([len(x["query"]) for x in self.calls],[24,1])
        self.assertFalse(self.cells)

    def test_version_mutation(self):
        self.behavior="mutation"
        with self.assertRaises(FAIL):
            self.score()
        self.assertEqual(len(self.calls),1)
        self.assertFalse(self.cells)

    def test_lse(self):
        self.behavior="lse"
        with self.assertRaises(FAIL):
            self.score()
        self.assertEqual(len(self.calls),1)

    def test_child_shape(self):
        self.behavior="reshape"
        with self.assertRaises(FAIL):
            self.score()
        self.assertEqual(len(self.calls),1)

    def test_non_target_uses_original(self):
        self.src["actual_seq_lengths"]=[25]
        result=self.score()
        self.assertEqual(len(self.calls),1)
        self.assertIs(result[0],self.parts[0])
        self.assertFalse(self.cells)
        self.assertTrue(self.report["errors"])

    def test_wrong_layer_rejected(self):
        self.site.layer=7
        with self.assertRaises(FAIL):
            self.score()
        self.assertFalse(self.calls)


if __name__=="__main__":
    unittest.main()
