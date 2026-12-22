"""Synthetic CPU controls for the bounded score observer, no device evidence."""
from copy import deepcopy
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch
import bounded30 as b
import open28
from test_interleave30 import memory, t, ERRORS


def site():
    m=ModuleType("bounded_test")
    exec(b.render(open28.render("1"*64)),m.__dict__)
    return m


class Binding(unittest.TestCase):
    def test_scoped_live_interface(self):
        src=b.render(open28.render("1"*64))
        self.assertIn(b"physical(3)!=5",src)
        self.assertIn(b'cells["serial"].cell_contents!=823',src)
        self.assertIn(b"for i in (3,7,43):",src)
        self.assertNotIn(b"_mapping30(",src)
        self.assertNotIn(b"_permute30(",src)
        self.assertNotIn(b"_shadow30(",src)
        self.assertEqual(site()._REQUIRED30,408*b.first.MIB)

    def test_unavailable_versions(self):
        v=dict.fromkeys(b.first.FIELDS,None)
        rec=dict(order=["native"],live_versions=[dict(v),dict(v),dict(v)])
        self.assertFalse(b.version_summary(rec)["all_readable"])
        rec["live_versions"][1]["value"]=1
        self.assertTrue(b.version_summary(rec)["changed"])


@unittest.skipIf(t is None,"CPU torch unavailable")
class Recovery(unittest.TestCase):
    def setUp(self):
        self.m=site()
        self.old_threads=t.get_num_threads()
        t.set_num_threads(1)
        self.addCleanup(t.set_num_threads,self.old_threads)
        self.pair=t.ones((2,2,128,256),dtype=t.bfloat16)
        q=t.ones((25,6,256),dtype=t.bfloat16)
        self.kw=dict(query=q,key=self.pair[:,0],value=self.pair[:,1],
                     atten_mask=t.zeros((2048,2048),dtype=t.bool),
                     block_table=t.zeros((18,260),dtype=t.int32),num_heads=6,
                     num_key_value_heads=1,scale=0.0625,input_layout="TND",
                     sparse_mode=3,block_size=128,
                     actual_seq_lengths=b.first.parent.QLENS,
                     actual_seq_lengths_kv=b.first.LENGTHS)
        self.log=[]
        self.original=(t.zeros_like(q),t.empty(0))
        owner=self

        class Operator:
            def __call__(self,**kw):
                for key in owner.kw:
                    owner.assertIs(kw[key],owner.kw[key])
                owner.log.append("default")
                if len(owner.log)==1:
                    return owner.original
                y=t.zeros_like(q)
                if len(owner.log)==3:
                    y[22,4,0]=-0.0
                return y,t.empty(0)

            def out(self,workspace,out,**kw):
                owner.assertFalse(workspace.any())
                for key in owner.kw:
                    owner.assertIs(kw[key],owner.kw[key])
                owner.log.append("zero")
                out[0][23,5,:3]=4.0
                return out
        self.tn=NS(npu_fused_infer_attention_score=Operator(),
                   _npu_fused_infer_attention_score_get_max_workspace=lambda **kw:t.ones(31))

    def observe(self,api):
        frame=dict(calls=[])
        with patch.object(t,"npu",api,create=True):
            result=self.m._out_ws29(t,self.tn,self.kw,43,frame)
        self.assertIs(result,self.original)
        self.assertFalse(result[0].view(t.int16).any())
        self.assertTrue((self.pair==1).all())
        return frame["calls"][0]

    def test_all_ten_pairs(self):
        entry=self.observe(memory(100,560,202,18))
        self.assertEqual(self.log,["default"]*3+["zero"]*2)
        self.assertTrue(b.validate_entry(entry))
        self.assertFalse(b.version_summary(entry)["changed"])
        self.assertEqual(entry["diffs"]["native_D2"]["row22"],1)
        self.assertEqual(entry["diffs"]["native_Z2"]["row23"],3)
        self.assertEqual(entry["diffs"]["Z1_Z2"]["total"],0)
        self.assertEqual(entry["diffs"]["D2_Z1"]["total"],4)
        self.assertEqual(len(entry["diffs"]),10)
        corrupt=deepcopy(entry)
        corrupt["budgets"][1]["free"]=0
        with self.assertRaises(ERRORS):
            b.validate_entry(corrupt)
        entry["diffs"].pop("D1_Z1")
        with self.assertRaises(ERRORS):
            b.validate_entry(entry)

    def test_low_memory_keeps_default_only(self):
        entry=self.observe(memory(100,500,200,20))
        self.assertFalse(b.validate_entry(entry))
        self.assertEqual(entry["order"],b.NAMES[:3])
        self.assertEqual(self.log,["default"]*3)
        self.assertEqual(entry["diffs"]["native_D2"]["row22"],1)
        self.assertEqual(len(entry["live_versions"]),7)
        self.assertEqual(entry["workspace"],[])

    def test_budget_rechecked(self):
        api=memory(100,600,200,20)
        free=iter([100,20])
        api.mem_get_info=lambda dev:(next(free)*b.first.MIB,32768*b.first.MIB)
        entry=self.observe(api)
        self.assertFalse(b.validate_entry(entry))
        self.assertEqual(self.log,["default"]*3+["zero"])
        self.assertEqual(len(entry["budgets"]),2)
        self.assertEqual(len(entry["diffs"]),6)

    def test_scratch_alias_refused(self):
        self.tn._npu_fused_infer_attention_score_get_max_workspace=lambda **kw:kw["query"]
        entry=self.observe(memory())
        self.assertFalse(b.validate_entry(entry))
        self.assertEqual(self.log,["default"]*3)
        self.assertEqual(entry["error"],"interleave30 scratch alias")
        self.assertTrue((self.kw["query"]==1).all())


if __name__=="__main__":
    unittest.main()
