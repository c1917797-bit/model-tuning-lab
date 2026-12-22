import copy
import sys
import textwrap
import unittest
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch
import torch
import guarded30 as guard
import q32free27
import test_livepages30 as parent


class Guard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parent.Live.setUpClass()
        cls.kw=parent.Live.kw
        site=ModuleType("mock_site")
        body=guard.render(q32free27.render("1"*64))
        assert body.count(b'kw["query"].device.index==rank')==1
        exec(body.replace(b'kw["query"].device.index==rank',b'kw["query"].device.type=="cpu"'),
             site.__dict__)
        start=body.index(b"        def fia(*args,**kwargs):")
        hook=textwrap.dedent(body[start:body.index(b"        # The wrapper applies",start)].decode())
        assert hook.count("result=op(")==1
        exec(hook,site.__dict__)
        cls.site=site

    def test_strided_bitwise_copy(self):
        with torch.inference_mode():
            q=torch.zeros(25,6,512,dtype=torch.bfloat16)[:,:,::2]
            q[0,0,0]=-0.0
            src=dict(self.kw,query=q,atten_mask=self.kw["atten_mask"].clone())
            used,stamp=self.site._guardcopy30(torch,src)
            for k in ("query","atten_mask"):
                self.assertIsNone(stamp[k]["external"])
                self.assertIsInstance(stamp[k]["actual"],int)
                self.assertFalse(used[k].is_inference())
                self.assertEqual(used[k].stride(),src[k].stride())
                self.assertNotEqual(used[k].data_ptr(),src[k].data_ptr())
            for k in ("key","value","block_table"):
                self.assertIs(used[k],src[k])
            used["query"][0,0,0]=0.0
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                self.site._guardstamp30(torch,src,used)

    def test_no_alias(self):
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            self.site._guardstamp30(torch,self.kw,self.kw)
        src=dict(self.kw,query=self.kw["query"][:1].expand(25,6,256))
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            self.site._guardcopy30(torch,src)

    def test_actual_single_call(self):
        trace=[]
        cells=[]
        report={"errors":[]}
        layer=3
        tensor=torch.zeros_like(self.kw["query"])
        sentinel=(tensor,None)
        def op(**kwargs):
            trace.append(kwargs)
            return sentinel
        self.site.__dict__.update(t=torch,thread=0,_thread26=lambda:0,op=op,cells=cells,
                                  report=report,layer=layer,self=NS(_layer_name=
                                  "language_model.model.layers.3.self_attn.attn"))
        npu=NS(current_stream=lambda:1,current_device=lambda:1,is_current_stream_capturing=lambda:False)
        with patch.object(torch,"npu",npu,create=True), \
             patch.object(torch.distributed,"get_rank",return_value=1), \
             patch.object(torch.distributed,"get_world_size",return_value=4), \
             patch.dict(sys.modules,{"tw_capture":NS(physical=lambda n:n+2)}),torch.inference_mode():
            src=dict(self.kw,query=self.kw["query"].clone(),atten_mask=self.kw["atten_mask"].clone())
            self.assertIs(self.site.fia(**src),sentinel)
        self.assertEqual(report["errors"],[])
        self.assertEqual(len(trace),1)
        self.assertEqual(len(cells),1)
        for k,x in src.items():
            if k in ("query","atten_mask"):
                self.assertFalse(trace[0][k].is_inference())
                self.assertIsNot(trace[0][k],x)
            else:
                self.assertIs(trace[0][k],x)
        data=cells[0][1]
        self.assertTrue(guard.audit_stamp(data))
        self.assertTrue(guard.prior.full.evidence(data)["stable"])
        self.assertIsNone(data["guard"]["before"]["query"]["external"])
        self.assertIsNone(data["guard"]["before"]["atten_mask"]["external"])
        bad=copy.deepcopy(data)
        bad["guard"]["after"]["query"]["sha256"]="0"*64
        self.assertFalse(guard.audit_stamp(bad))
        data["guard"]["after"]["query"]["actual"]=None
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            guard.audit_stamp(data)


if __name__=="__main__":
    unittest.main()
