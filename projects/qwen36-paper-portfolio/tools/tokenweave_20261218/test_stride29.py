import unittest
from types import ModuleType,SimpleNamespace as NS
from unittest.mock import patch
import torch
import open28
import q32free27
import stride29


class Paged(unittest.TestCase):
    def test_strided_but_logically_dense(self):
        for parent in (q32free27,open28):
            site=ModuleType("mock_site")
            exec(stride29.render(parent.render("1"*64)),site.__dict__)
        n,p=260,128
        data=torch.zeros(n,2,p,256,dtype=torch.bfloat16)
        k,v=data[:,0],data[:,1]
        q=torch.ones(25,6,256,dtype=k.dtype)
        self.assertFalse(k.is_contiguous())
        key=dict(query=q,key=k,value=v,atten_mask=torch.ones(2048,2048,dtype=torch.bool).triu_(1),
                 block_table=torch.arange(n,dtype=torch.int32).repeat(13,1),num_heads=6,num_key_value_heads=1,
                 scale=0.0625,input_layout="TND",sparse_mode=3,block_size=p,
                 actual_seq_lengths=list(range(2,25,2))+[25],actual_seq_lengths_kv=site._KV29)
        with patch.object(torch,"npu",NS(current_stream=lambda:1),create=True):
            pair,held=site._hold_kv29(torch,key,(q,),3)
            doc=site._describe_kv29(torch,held)
            self.assertEqual(doc["strides"],[[65536,256,1]]*2)
            self.assertEqual(doc["key"],doc["value"])
            self.assertEqual(doc["tokens"],33274)
            self.assertTrue(doc["triangular"])
            key["key"]=k.as_strided(k.shape,(0,256,1))
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                site._hold_kv29(torch,key,(q,),3)


if __name__=="__main__":
    unittest.main()
