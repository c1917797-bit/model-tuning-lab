"""Synthetic TP4 replay tests. No serving credentials, model or hardware."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import q64native27 as n
import test_q64free27 as fx
from test_q64free27 import ordered,launcher


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fx.Launch.setUpClass()
        cls.addClassCleanup(fx.Launch.doClassCleanups)

    def stage(self,ctx,role,_):
        root=self.root/"mock-native"/role
        root.mkdir(parents=True)
        plan,tree=n.expected(ctx,root,role,1)
        env,pins=ctx.mp.stage(ctx.h,root,plan["spec"])
        self.assertEqual((env,pins),(plan["plugin_env"],plan["plugin_hashes"]))
        self.assertEqual(plan["launcher_sha"],n.digest(n.__file__))
        self.assertEqual(set(pins),{"tw_wave.py","tw_observe.py","tw_capture.py"})
        self.assertEqual(env["VLLM_PLUGINS"],"ascend,q38_observe,q38_wave")
        self.assertEqual(pins["tw_observe.py"],self.ctx.rendered["tw_observe.py"])
        window=(root/"site/tw_wave.py").read_bytes()
        self.assertEqual(window,n.legacy.nat.render(ctx.keys))
        self.assertNotIn(self.source.name.encode(),window)
        n.base.q64.check_site(root,tree)
        launcher.emit(root/"ENTRY_PLAN.json",[plan])
        ordered.admission(root,pins["tw_wave.py"],ctx.keys,1056)
        return root

    def test_native_scope_and_comparison(self):
        fixture=fx.Launch()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.root=fixture.root
        self.ctx=fixture.ctx
        _,self.source,pin=fixture.observed("Bobs")
        with patch.dict(n.z.OBS.fc.INPUTS,{65536:("input",pin,0)}):
            native,source=n.prepare(self.ctx,self.source,fixture.receipts)
            self.assertFalse(n.covered(source))  # synthetic prior covers four-slot, not two-slot
            fixture.ctx=native
            with patch.object(fixture,"stage",self.stage),patch.object(n.z,"expected",n.expected), \
                 patch.object(n.z,"inspect",side_effect=lambda ctx,owner,*args:n.inspect(ctx,owner)):
                replay,owner,other=fixture.observed("Aobs")
            self.assertEqual(other,pin)
            out=n.compare(native,source,replay)
            self.assertFalse(out["replay_exact"])
            self.assertEqual(out["alignment"]["http"]["measured_exact"],31)
            self.assertEqual(out["logical_rows"]["totals"]["total"],34*12)
            self.assertTrue(out["gates"]["layout"] and out["gates"]["first_appearance"])
            self.assertFalse(out["gates"]["first_logits"])
            self.assertTrue(out["gates"]["projection_same_before"])
            self.assertTrue(out["gates"]["focus_all_rows"])
            self.assertEqual(set(out["focus_agreements"].values()),{48})
            with self.assertRaisesRegex(ValueError,"native Q64 only"):
                n.expected(native,Path("/plan/Bobs"),"Bobs",1)
            with self.assertRaisesRegex(ValueError,"independent replay"):
                n.inspect(native,self.source)
            # Isolate output, coverage, and hidden-state gates on in-memory test doubles.
            source=deepcopy(source)
            observed=source[0][0]["summary"]
            self.assertEqual(observed["uncovered_rows"],[7170])
            self.assertEqual(observed["vtc22"]["unverified_shape_layer_count"],48)
            observed["uncovered_rows"]=[]
            observed["vtc22"].update(unverified_shape_layer_count=0,unverified_shapes=[])
            a,x,_=replay[0]
            b,y,_=source[0]
            b["rows"][6]["ids"]=a["rows"][6]["ids"]
            y["records"]["request-04"]=x["records"]["request-04"]
            self.assertTrue(n.compare(native,source,replay)["replay_exact"])
            changed=deepcopy(source)
            changed[1][26]["hidden"]="c"*64
            result=n.compare(native,changed,replay)
            self.assertTrue(result["gates"]["output"])
            self.assertFalse(result["gates"]["focus_hidden"] or result["replay_exact"])
            self.assertEqual(result["focus_scan"]["per_request_prefix_first_changes"]["hidden"],27)
            changed=deepcopy(source)
            changed[0][0]["summary"]["vtc22"]["unverified_shape_layer_count"]=1
            self.assertFalse(n.covered(changed))
            self.assertFalse(n.compare(native,changed,replay)["replay_exact"])
            changed=deepcopy(source)
            changed[0][0]["summary"]["uncovered_rows"]=[7200]
            self.assertFalse(n.covered(changed))
            self.assertFalse(n.compare(native,changed,replay)["replay_exact"])
            path=owner/"Aobs/q38_wave/core-102.jsonl"
            path.write_bytes(path.read_bytes().replace(b'"priority":0',b'"priority":2',1))
            with self.assertRaisesRegex(ValueError,"priority"):
                n.inspect(native,owner)


if __name__=="__main__":
    unittest.main()
