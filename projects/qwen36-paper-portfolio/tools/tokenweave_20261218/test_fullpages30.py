import copy
import unittest
import sys
from unittest.mock import patch
from types import ModuleType, SimpleNamespace as NS
import torch
import open28
import q32free27
import fullpages30 as full
import test_livepages30 as parent


class Full(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parent.Live.setUpClass()
        cls.kw=parent.Live.kw
        cls.q=parent.Live.q
        cls.data=parent.Live.data
        for model in (q32free27,open28):
            site=ModuleType("mock_site")
            body=full.render(model.render("1"*64))
            start=body.index(b"        def fia(*args,**kwargs):")
            hook=body[start:body.index(b"        # The wrapper applies",start)]
            assert hook.count(b"result=op(*args,**kwargs)")==1
            assert hook.index(b"entered=_readfull30")<hook.index(b"result=op(")<hook.index(b"_hold_kv29(")
            exec(body.replace(b'kw["query"].device.index==3',b'kw["query"].device.type=="cpu"'),
                 site.__dict__)
        cls.site=site

    def call(self,change=False):
        with patch.object(torch,"npu",NS(current_stream=lambda:1,current_device=lambda:3),create=True), \
             patch.object(torch.distributed,"get_rank",return_value=3), \
             patch.dict(sys.modules,{"tw_capture":NS(physical=lambda n:n+2)}):
            pre=self.site._readfull30(torch,self.kw,23)
            if change:
                self.data[-1,0,120].fill_(3)
            cell=self.site._hold_kv29(torch,self.kw,(self.q,),23,pre)
            doc=self.site._finish_kv29(torch,cell)
            self.assertEqual(doc["layer"],23)
            return doc["logical_kv"]

    def test_hash_and_versions(self):
        before=self.data._version
        post=self.call()
        self.assertEqual(before,self.data._version)
        self.assertTrue(full.evidence(post)["stable"])
        post["versions_before"][2]=post["versions_after"][2]=None
        post["pre"]["versions_before"][2]=post["pre"]["versions_after"][2]=None
        v=full.evidence(post)
        self.assertEqual(v["unreadable"],["mask"])
        self.assertFalse(v["stable"])
        self.assertTrue(v["bytes_equal"])
        post["pre"]["mask"]="b"*64
        self.assertFalse(full.evidence(post)["bytes_equal"])

    def test_mutation_detected(self):
        try:
            v=full.evidence(self.call(True))
            self.assertIn("key",v["changed"])
            self.assertIn("key",v["byte_differences"])
            self.assertFalse(v["stable"])
        finally:
            self.data.zero_()

    def test_all_layers(self):
        doc=self.call()
        cells=[dict(layer=i,query=doc["query"],score=["2"*64]*2) for i in full.LAYERS]
        calls=[dict(layer=i,logical_kv=copy.deepcopy(doc)) for i in full.LAYERS]
        with patch.object(full.kv.base,"verify",return_value=dict(complete=True,layers=cells)):
            out=full.verify({"score_calls":calls},[],[])
            self.assertEqual([x["layer"] for x in out["layers"] if "logical_kv" in x],list(full.LAYERS))
        a=dict(kv_layers=list(full.LAYERS),sample_window=full.WINDOW,
               ranks=[{}, {}, {}, out],physical=5,logical=3)
        b=copy.deepcopy(a)
        scope=dict(comparable=True,first_by_row=[None,None],first_observed_boundary=None)
        with patch.object(full.kv.base,"compare",return_value=scope):
            self.assertTrue(full.compare(a,b)["comparable"])
            c=b["ranks"][3]["layers"][5]
            c["score"][0]="3"*64
            d=c["logical_kv"]
            d["pre"]["versions_before"][2]=d["pre"]["versions_after"][2]=None
            d["versions_before"][2]=d["versions_after"][2]=None
            report=full.compare(a,b)
            self.assertFalse(report["comparable"])
            item=report["layers"][5]
            self.assertEqual(item["layer"],23)
            self.assertTrue(item["rows"][0]["matching_digests"])
            self.assertFalse(item["rows"][0]["score_digest_equal"])
            d["pre"]["key"]["history"]="4"*64
            row=full.compare(a,b)["layers"][5]["rows"][0]
            self.assertIn("key.history",row["pre_differences"])
            self.assertFalse(row["matching_digests"])


if __name__=="__main__":
    unittest.main()
