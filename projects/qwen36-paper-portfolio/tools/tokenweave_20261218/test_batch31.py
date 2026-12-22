import copy
import sys
import textwrap
import unittest
from types import ModuleType,SimpleNamespace as NS
from unittest.mock import patch
import torch
import open28
import q32free27
import batch31 as probe
import test_livepages30 as parent


class Batch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads=torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads,threads)
        parent.Live.setUpClass()
        cls.kw=parent.Live.kw
        for model in (q32free27,open28):
            site=ModuleType("mock_site")
            body=probe.render(model.render("1"*64))
            assert body.count(b'kw["query"].device.index==rank')==1
            exec(body.replace(b'kw["query"].device.index==rank',b'kw["query"].device.type=="cpu"'),
                 site.__dict__)
            start=body.index(b"        def fia(*args,**kwargs):")
            hook=textwrap.dedent(body[start:body.index(b"        # The wrapper applies",start)].decode())
            assert hook.count("result=op(")==1
            exec(hook,site.__dict__)
        cls.site=site
        trace=[]
        cells=[]
        report={"errors":[]}
        out=(torch.zeros_like(cls.kw["query"]),None)
        def op(**kwargs):
            trace.append(kwargs)
            return out
        site.__dict__.update(t=torch,thread=0,_thread26=lambda:0,op=op,cells=cells,
                             report=report,layer=3,self=NS(_layer_name=
                             "language_model.model.layers.3.self_attn.attn"))
        npu=NS(current_stream=lambda:1,current_device=lambda:1,is_current_stream_capturing=lambda:False)
        with patch.object(torch,"npu",npu,create=True), \
             patch.object(torch.distributed,"get_rank",return_value=1), \
             patch.object(torch.distributed,"get_world_size",return_value=4), \
             patch.dict(sys.modules,{"tw_capture":NS(physical=lambda n:n+2)}):
            result=site.fia(**cls.kw)
            assert result is out and len(trace)==1 and all(trace[0][k] is v for k,v in cls.kw.items())
            assert not report["errors"],report
            cls.layer=site._finish_kv29(torch,cells[0])

    def test_exact_coverage(self):
        self.assertEqual(probe.validate(self.layer),dict(changed=[],unreadable=[]))
        b=self.layer["logical_kv"]["pre"]["batch31"]
        self.assertEqual(sum(r["width"] for r in b["slots"]),25)
        self.assertEqual(b["slots"][11]["query"],self.layer["query"])
        self.assertIsNone(b["slots"][-1]["key"]["draft"])
        self.assertNotEqual(b["slots"][0]["key"]["history"],b["slots"][1]["key"]["history"])

    def test_versions_and_coverage(self):
        x=copy.deepcopy(self.layer)
        data=x["logical_kv"]["pre"]["batch31"]
        for row in data["versions"]:
            row[0]=row[3]=None
        data["versions"][3][1]+=1
        self.assertEqual(probe.validate(x),dict(unreadable=["query","atten_mask"],changed=["key"]))
        data["slots"].pop()
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            probe.validate(x)

    def test_omit_inactive(self):
        x=torch.zeros((2,128,256),dtype=torch.bfloat16)
        idx=torch.tensor([1,0])
        fn=self.site._slothash31
        a=fn(torch,x,idx,130,2)
        x[0,2:].fill_(float("nan"))
        self.assertEqual(fn(torch,x,idx,130,2),a)
        x[0,1]=1
        b=fn(torch,x,idx,130,2)
        self.assertEqual([k for k in a if b[k]!=a[k]],["draft"])
        x[0,0]=float("nan")
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            fn(torch,x,idx,130,2)

    def test_crossrank_first(self):
        data=self.layer["logical_kv"]
        cells=[dict(copy.deepcopy(self.layer),layer=i,versions=probe.prior.full.evidence(data),
                    input=["0"*64]*2,local=["0"*64]*2,after=["0"*64]*2)
               for i in probe.LAYERS]
        orig=probe.prior
        a=dict(kv_layers=list(probe.LAYERS),sample_window=orig.WINDOW,mapping=orig.MAPPING,
               ranks=[dict(m,kv_layers=list(probe.LAYERS),layers=copy.deepcopy(cells))
                      for m in orig.MAPPING],complete=True,device_bound=True,
               inputs_sha256="d"*64,reductions_agree=True,batch_complete=True,batch_checks=64,
               focus=[dict(hidden="x",logits="y",choice="z")]*2)
        a.update(orig.coverage(a))
        b=copy.deepcopy(a)
        def slot(rank,i,j):
            return b["ranks"][rank]["layers"][i]["logical_kv"]["pre"]["batch31"]["slots"][j]
        slot(0,1,1)["query"][0]="1"*64
        slot(3,0,9)["value"]["draft"]="3"*64
        slot(2,0,5)["table"]="4"*64
        slot(1,0,8)["score"][1]="5"*64
        out=probe.compare(a,b)
        self.assertFalse(out["comparable"])
        self.assertEqual(out["first_content"]["slot"],9)
        self.assertEqual(out["first_content"]["physical"],5)
        self.assertEqual(out["first_content"]["layer"],3)
        self.assertEqual(out["first_table"]["slot"],5)
        self.assertTrue(out["first_table"]["matching_digests"])
        self.assertEqual(out["first_score"]["score_changed_rows"],[17])
        self.assertEqual(out["first_by_row"],[None,None])


if __name__=="__main__":
    unittest.main()
