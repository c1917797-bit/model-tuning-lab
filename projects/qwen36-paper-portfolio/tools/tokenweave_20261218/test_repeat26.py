"""Synthetic CPU controls, with no production prompts, devices or pages."""
from copy import deepcopy
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import repeat26 as f
import test_order24 as fixture
import tw_capture
try:
    import torch
except ImportError:
    torch=None


def site():
    module=ModuleType("mock_site")
    exec(f.render("1"*64),module.__dict__)
    return module


@unittest.skipIf(torch is None,"CPU torch unavailable")
class Repeat(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.m=site()
        self.q=torch.zeros(25,6,256,dtype=torch.bfloat16)
        self.calls=0
        self.kw=dict(query=self.q,key=None,value=None,atten_mask=torch.ones(5,5),
                     block_table=torch.ones(13,300),input_layout="TND",block_size=128,scale=0.0625,
                     actual_seq_lengths=list(range(2,25,2))+[25],actual_seq_lengths_kv=[33247]*13,
                     num_heads=6,num_key_value_heads=1,sparse_mode=3)

    def fake(self,**kw):
        self.calls+=1
        x=kw["query"].clone()
        if len(x)==2:
            x[1,2,4]=2
        if self.calls==3:
            x[22,4,0]=1
        return x,None

    def observed(self):
        first=self.fake(**self.kw)
        data=self.m._fia_controls26(torch,self.fake,self.kw,first,19)
        self.assertEqual(self.calls,8)
        self.assertEqual(first[0].sum().item(),0)
        return self.m._fia_audit26(torch,data)

    def test_isolation(self):
        x=self.observed()
        self.assertEqual(x["repeats"][1]["target"][4],1)
        self.assertEqual(x["single_repeat"]["total"],0)
        self.assertEqual(x["geometry"]["draft"][2],1)
        self.assertEqual(x["geometry"]["total"],1)

    def test_incomplete(self):
        item=self.observed()
        items=[dict(item,layer=i) for i in range(3,64,4)]
        self.assertEqual(f.summarize(items)["full_repeats"],80)
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            f.summarize(items[:-1])
        items[2]["repeats"][1]["total"]=0
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            f.summarize(items)

    def test_no_out_variant(self):
        self.kw["out"]=self.q
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            self.m._fia_controls26(torch,self.fake,self.kw,(self.q,None),19)
        self.assertEqual(self.calls,0)


class Site(unittest.TestCase):
    def test_same_probe_on_both(self):
        fixture.Ordered.setUp(self)
        a,_=fixture.Ordered.native(self)
        p=self.ctx
        f.t.s.configure(p,a,None,"test",self.deploy)
        p.prompt=f.t.OBS.token_hash(p.prompts[f.t.I])
        p.rendered["tw_observe.py"]=f.w.sha(f.w.render(p.prompt))
        with patch.object(f.t.n,"A1",a["summary"]["owner"]):
            ctx=f.t.v.vanilla(p,a)
        with patch.object(f.t.v,"setup",return_value=(ctx,a,p)):
            native,_,parent=f.setup(None,None)
        for obj,role in ((native,"Aobs"),(parent,"Bobs")):
            plan,_=f.expected(obj,Path("/plan")/role,role,1)
            self.assertEqual(plan["launcher_sha"],f.digest(f.__file__))
            self.assertEqual(plan["plugin_hashes"]["tw_observe.py"],f.w.sha(f.render(p.prompt)))
            self.assertEqual("tw_live.py" in plan["plugin_hashes"],role=="Bobs")
            self.assertEqual(plan["natural_replay"]["device_impl"],f.DEVICE)


if __name__=="__main__":
    unittest.main()
