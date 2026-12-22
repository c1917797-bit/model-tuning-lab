import copy
import sys
import unittest
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

import torch
import open28
import q32free27
import livepages30 as live


class Live(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for parent in (q32free27,open28):
            site=ModuleType("mock_site")
            body=live.render(parent.render("1"*64))
            assert body.count(b'kw["query"].device.index==3')==1
            exec(body.replace(b'kw["query"].device.index==3',b'kw["query"].device.type=="cpu"'),
                 site.__dict__)
        cls.site=site
        cls.data=torch.zeros(260,2,128,256,dtype=torch.bfloat16)
        cls.q=torch.ones(25,6,256,dtype=cls.data.dtype)
        cls.kw=dict(query=cls.q,key=cls.data[:,0],value=cls.data[:,1],
                    atten_mask=torch.ones(2048,2048,dtype=torch.bool).triu_(1),
                    block_table=torch.arange(260,dtype=torch.int32).repeat(13,1),
                    num_heads=6,num_key_value_heads=1,scale=0.0625,input_layout="TND",
                    sparse_mode=3,block_size=128,actual_seq_lengths=list(range(2,25,2))+[25],
                    actual_seq_lengths_kv=site._KV29)

    def hold(self,layer=43,rank=3):
        with patch.object(torch,"npu",NS(current_stream=lambda:1,current_device=lambda:3),create=True), \
             patch.object(torch.distributed,"get_rank",return_value=rank), \
             patch.dict(sys.modules,{"tw_capture":NS(physical=lambda n:n+2)}):
            return self.site._hold_kv29(torch,self.kw,(self.q,),layer)

    def test_scoped_immediate(self):
        self.assertIsNone(self.hold(11)[1])
        self.assertIsNone(self.hold(rank=0)[1])
        start=self.data._version
        cell=self.hold()
        self.assertEqual(self.data._version,start)
        self.assertEqual(live.flags(cell[1]),dict(unreadable=[],changed=[]))
        self.assertEqual(cell[1]["key"],cell[1]["value"])
        self.assertEqual(cell[1]["active_last"],122)
        try:
            self.data[-1,0,120].fill_(2)
            doc=self.site._finish_kv29(torch,cell)
            current=self.hold()[1]
            self.assertEqual(doc["layer"],43)
            self.assertEqual(doc["logical_kv"]["key"],current["value"])
            self.assertNotEqual(doc["logical_kv"]["key"]["target"],current["key"]["target"])
            self.data[-1,0,122:].fill_(float("nan"))
            self.assertEqual(self.hold()[1]["key"],current["key"])
        finally:
            self.data.zero_()

    def test_chunk_matches_stride(self):
        plain=ModuleType("plain")
        exec(live.stride.render(q32free27.render("1"*64)),plain.__dict__)
        index=torch.arange(259,-1,-1)
        try:
            self.data[:,0,:,0]=torch.arange(260).view(-1,1)
            for n in (33274,33153):
                args=torch,self.data[:,0],index,128,n
                self.assertEqual(self.site._logical_kv29(*args),plain._logical_kv29(*args))
        finally:
            self.data.zero_()

    def test_physical_layer_and_missing_mask(self):
        data=self.hold()[1]
        cells=[dict(layer=i) for i in live.kv.base.LAYERS]
        calls=[dict(layer=i,logical_kv=copy.deepcopy(data)) for i in live.LAYERS]
        with patch.object(live.kv.base,"verify",return_value=dict(complete=True,layers=cells)):
            out=live.verify({"score_calls":calls},[],[])
            self.assertEqual([x["layer"] for x in out["layers"] if "logical_kv" in x],[3,7,43])
        a=dict(kv_layers=list(live.LAYERS),sample_window="post-score immediate",
               ranks=[{}, {}, {}, out],physical=5,logical=3)
        for c in cells:
            c.update(query=["0"*64]*2,score=["1"*64]*2)
        b=copy.deepcopy(a)
        scope=dict(comparable=True,first_by_row=[None,None],first_observed_boundary=None)
        with patch.object(live.kv.base,"compare",return_value=scope):
            self.assertTrue(live.compare(a,b)["comparable"])
            c=b["ranks"][3]["layers"][10]
            c["score"][0]="2"*64
            d=c["logical_kv"]
            d["versions_before"][2]=d["versions_after"][2]=None
            report=live.compare(a,b)
            self.assertFalse(report["comparable"])
            item=report["layers"][2]
            self.assertEqual(item["versions"][1]["unreadable"],["mask"])
            self.assertFalse(item["rows"][0]["score_digest_equal"])
            d["versions_after"][0]+=1
            self.assertEqual(live.flags(d)["changed"],["key"])


if __name__=="__main__":
    unittest.main()
