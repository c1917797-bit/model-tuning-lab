"""Original single-call guard plus a nonzero scratch canary."""
import unittest
from unittest.mock import patch
from types import ModuleType, SimpleNamespace as NS
import clear29
import q32free27
import test_workspace29 as w


class Initialized(unittest.TestCase):
    @unittest.skipIf(w.torch is None,"torch")
    def test_isolated_initialization(self):
        torch=w.torch
        q=torch.ones((25,6,256),dtype=torch.bfloat16)
        k=torch.ones((5,128,256),dtype=q.dtype)
        v=k.clone()
        ws=torch.full((2051,),199,dtype=torch.uint8)
        m=ModuleType("mock_site")
        exec(clear29.render(q32free27.render("1"*64)),m.__dict__)
        calls=[]
        def out(**kw):
            self.assertIs(kw["workspace"],ws)
            self.assertFalse(ws.any())
            self.assertTrue(q.all() and k.all() and v.all())
            calls.append(1)
            kw["out"][0].fill_(4)
            return tuple(kw["out"])
        tn=NS(npu_fused_infer_attention_score=NS(out=out),
              _npu_fused_infer_attention_score_get_max_workspace=lambda **kw:ws)
        rec=dict(calls=[],kv=[33274]*12+[33279])
        kw=dict(query=q,key=k,value=v,atten_mask=torch.ones(1,1,dtype=torch.bool),
                block_table=torch.ones(13,300,dtype=torch.int32),num_heads=6,num_key_value_heads=1,
                scale=0.0625,input_layout="TND",sparse_mode=3,block_size=128,
                actual_seq_lengths=m._QLENS29,actual_seq_lengths_kv=rec["kv"])
        with patch.object(torch,"npu",NS(current_stream=lambda:1),create=True):
            result=m._out_ws29(torch,tn,kw,3,rec)
        self.assertTrue((result[0]==4).all())
        self.assertEqual(calls,[1])
        self.assertTrue(rec["calls"][0]["cleared"])
        ws=q
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            with patch.object(torch,"npu",NS(current_stream=lambda:1),create=True):
                m._out_ws29(torch,tn,kw,7,rec)
        self.assertTrue(q.all())
        self.assertEqual(calls,[1])


if __name__=="__main__":
    unittest.main()
