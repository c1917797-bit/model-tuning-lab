import copy
import sys
import unittest
from unittest.mock import patch
from types import ModuleType, SimpleNamespace as NS
import torch
import open28
import q32free27
import allranks30 as probe
import test_livepages30 as parent


class AllRanks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parent.Live.setUpClass()
        cls.kw=parent.Live.kw
        cls.q=parent.Live.q
        cls.data=parent.Live.data
        for model in (q32free27,open28):
            site=ModuleType("mock_site")
            body=probe.render(model.render("1"*64))
            start=body.index(b"        def fia(*args,**kwargs):")
            hook=body[start:body.index(b"        # The wrapper applies",start)]
            assert hook.count(b"result=op(*args,**kwargs)")==1
            assert hook.index(b"entered=_readfull30")<hook.index(b"result=op(")<hook.index(b"_hold_kv29(")
            assert body.count(b'kw["query"].device.index==rank')==1
            exec(body.replace(b'kw["query"].device.index==rank',b'kw["query"].device.type=="cpu"'),
                 site.__dict__)
        cls.site=site

    def snapshot(self,rank,wrong=False):
        with patch.object(torch,"npu",NS(current_stream=lambda:1,current_device=lambda:rank),create=True), \
             patch.object(torch.distributed,"get_rank",return_value=rank), \
             patch.object(torch.distributed,"get_world_size",return_value=4), \
             patch.dict(sys.modules,{"tw_capture":NS(physical=lambda n:n+2+int(wrong))}):
            pre=self.site._readfull30(torch,self.kw,3)
            cell=self.site._hold_kv29(torch,self.kw,(self.q,),3,pre)
            doc=self.site._finish_kv29(torch,cell)
            self.assertEqual(doc["layer"],3)
            return doc["logical_kv"]

    def fixture(self):
        doc=self.snapshot(0)
        cells=[]
        for layer in probe.LAYERS:
            cell=dict(layer=layer,logical_kv=copy.deepcopy(doc),versions=probe.full.evidence(doc))
            cell.update({k:["0"*64]*2 for k in probe.kv.base.STAGES})
            cell["query"]=list(doc["query"])
            cells.append(cell)
        result=dict(kv_layers=list(probe.LAYERS),sample_window=probe.WINDOW,mapping=probe.MAPPING,
                    ranks=[dict(m,kv_layers=list(probe.LAYERS),layers=copy.deepcopy(cells))
                           for m in probe.MAPPING],complete=True,device_bound=True,
                    inputs_sha256="d"*64,reductions_agree=True,
                    focus=[dict(hidden="x",logits="y",choice="z")]*2)
        result.update(probe.coverage(result))
        return result

    def test_device_guards(self):
        v=self.data._version
        for rank in range(4):
            self.assertTrue(probe.full.evidence(self.snapshot(rank))["stable"])
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                self.snapshot(rank,True)
        self.assertEqual(v,self.data._version)

    def test_all_ranks_and_original_boundary(self):
        a=self.fixture()
        b=copy.deepcopy(a)
        self.assertTrue(probe.compare(a,b)["comparable"])
        b["ranks"][0]["layers"][0]["score"][0]="1"*64
        card=b["ranks"][3]["layers"][5]
        for doc in (card["logical_kv"],card["logical_kv"]["pre"]):
            doc["versions_before"][2]=doc["versions_after"][2]=None
            doc["q_versions"]=[None,None]
        card["versions"]=probe.full.evidence(card["logical_kv"])
        b.update(probe.coverage(b))
        self.assertFalse(b["exact"])
        self.assertTrue(b["pre_post_bytes_equal"])
        result=probe.compare(a,b)
        self.assertEqual(result["first_by_row"][0],dict(layer=3,stage="score",flat=22,ranks=[0]))
        self.assertIsNone(result["first_by_row"][1])
        self.assertEqual(sum(len(s["layers"]) for s in result["ranks"]),64)
        self.assertFalse(result["comparable"])
        row=result["ranks"][0]["layers"][0]["rows"][0]
        self.assertTrue(row["matching_digests"])
        self.assertFalse(row["score_digest_equal"])
        self.assertEqual(card["versions"]["unreadable"],["mask","query"])
        self.assertFalse(result["ranks"][3]["layers"][5]["rows"][0]["comparable"])
        card["logical_kv"]["pre"]["key"]["history"]="7"*64
        card["versions"]=probe.full.evidence(card["logical_kv"])
        b.update(probe.coverage(b))
        self.assertIn("key.history",probe.compare(a,b)["ranks"][3]["layers"][5]["rows"][0]["pre_differences"])

    def test_binding_and_coverage(self):
        s=self.fixture()
        s["ranks"][1]["physical"]=2
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            probe.coverage(s)
        s["ranks"][1]["physical"]=3
        s["ranks"][2]["layers"].pop()
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            probe.coverage(s)


if __name__=="__main__":
    unittest.main()
