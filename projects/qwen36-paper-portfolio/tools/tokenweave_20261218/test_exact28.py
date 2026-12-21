"""CPU validation without service inputs or device access."""
from copy import deepcopy
from pathlib import Path
from types import ModuleType,SimpleNamespace as NS
import unittest
from unittest.mock import patch

import exact28 as f
import test_fia27 as prior

torch=prior.torch


class Binding(unittest.TestCase):
    def test_native_launcher(self):
        prior.fixture.Ordered.setUp(self)
        a,_=prior.fixture.Ordered.native(self)
        p=self.ctx
        f.t.s.configure(p,a,None,"test",self.deploy)
        p.prompt=f.t.OBS.token_hash(p.prompts[f.t.I])
        p.rendered["tw_observe.py"]=f.w.sha(f.w.render(p.prompt))
        with patch.object(f.t.n,"A1",a["summary"]["owner"]):
            ctx=f.t.v.vanilla(p,a)
        with patch.object(f.t.v,"setup",return_value=(ctx,a,p)):
            native,_,_=f.setup(None,None)
        plan,_=f.expected(native,Path("/plan")/"Aobs","Aobs",1)
        self.assertEqual(plan["launcher_sha"],f.digest(f.__file__))
        self.assertEqual(plan["plugin_hashes"]["tw_observe.py"],f.w.sha(f.render(p.prompt)))
        self.assertNotIn("tw_live.py",plan["plugin_hashes"])
        self.assertEqual(plan["natural_replay"]["drift28_full"],f.LAYERS)
        self.assertEqual(plan["natural_replay"]["exact28_fences"],f.FENCES)
        self.assertNotIn("drift28_tail_pages",plan["natural_replay"])
        self.assertEqual(plan["natural_replay"]["drift28_layers"],list(range(3,64,4)))

    def test_guard_drift(self):
        with patch.dict(f.PINS,{"drift28_probe.py":"1"*64}):
            with self.assertRaises((ValueError,RuntimeError)):
                f.render("1"*64)


@unittest.skipIf(torch is None,"CPU torch unavailable")
class Site(unittest.TestCase):
    def setUp(self):
        prior.Site.setUp(self)
        m=self.m=ModuleType("mock_site28")
        exec(f.render("1"*64),m.__dict__)
        self.pos=torch.arange(25,dtype=torch.int64)
        self.positions=[[m.digest([i]) for i in range(25)]]
        self.device=NS()
        self.layer=47
        self.stream=NS(synchronize=lambda:self.log.append("fence"))

    def execute(self,mutate=None,split=False):
        def op(**kw):
            self.log.append("call")
            self.calls+=1
            if mutate and self.calls<=2:
                mutate(kw,self.calls)
            if self.calls==1 and split:
                z=kw["query"].clone()
                z[22,4,0]=1
                return z,None
            return kw["query"],None
        g=self.m._Read28(self.t,self.report,self.layer,self.pos)
        g.capture(self.kw,initial=True)
        result=op(**self.kw)
        data=self.m._fia_controls26(self.t,g.wrap(op),self.kw,result,self.layer)
        self.assertEqual(self.calls,8)
        self.assertEqual(self.log,["call","record","sync","record","sync","fence","call",
                                   "fence","record","sync"]+["call"]*6)
        self.point=g.finish(data)
        self.assertIsNone(g.pre)
        self.assertFalse(g.host)
        self.assertEqual(float(result[0][22,4,0]),float(split))
        self.item=self.m._fia_audit26(self.t,data)
        return self.inspect(self.point)

    def inspect(self,point):
        return f.inspect(point,self.item,self.lengths,self.positions)

    def test_full_scope_order_output(self):
        obs=self.execute(split=True)
        self.assertTrue(obs["sampled_inputs_stable"])
        self.assertTrue(obs["full_slot11_kv"])
        self.assertEqual(obs["kv_start"],0)
        self.assertEqual(obs["repeat_delta"],[1]*5)
        self.assertEqual(obs["fences"],[[k,True] for k in f.FENCES])
        self.assertEqual(obs["offloads"],3)
        self.assertNotIn("data_ptr",str(self.point))
        for layer in f.LAYERS:
            self.item["layer"]=self.point["layer"]=layer
            self.assertTrue(self.inspect(self.point)["full_slot11_kv"])

    def test_hidden_page_and_mask_drift(self):
        self.layer=55
        def mutate(kw,i):
            if i==1:
                kw["key"][260,0,0,0]=4
                kw["atten_mask"][128,0]=1
            else:
                kw["value"][255,0,12]=1
        obs=self.execute(mutate)
        self.assertFalse(obs["sampled_inputs_stable"])
        self.assertEqual(set(obs["value_changes"][0]),{"key.prefix","mask"})
        self.assertEqual(obs["value_changes"][1],["value.prefix"])

    def test_reject_incomplete(self):
        obs=self.execute()
        details=[dict(obs,layer=i) for i in f.LAYERS]
        good=dict(drift28_complete=True,ranks=[dict(drift28=deepcopy(details)) for _ in range(4)])
        self.assertTrue(f.coverage(good))
        self.assertFalse(f.coverage(dict(good,ranks=good["ranks"][:3])))
        good["ranks"][2]["drift28"].pop()
        self.assertFalse(f.coverage(good))
        point=deepcopy(self.point)
        point["fences"][0][1]=False
        self.assertFalse(self.inspect(point)["sampled_inputs_stable"])
        for bad in ("snapshots","fences","order","offloads","tail","mask"):
            point=deepcopy(self.point)
            if bad=="offloads":
                point["offloads"]=2
            elif bad=="order":
                point["fences"].reverse()
            elif bad=="tail":
                point["snapshots"][2]["meta"]["kv_start"]=33024
            elif bad=="mask":
                point["snapshots"][0]["meta"]["mask_rows"]=2
            else:
                point[bad].pop()
            with self.assertRaises((ValueError,RuntimeError)):
                self.inspect(point)


if __name__=="__main__":
    unittest.main()
