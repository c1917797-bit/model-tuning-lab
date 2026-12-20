"""CPU-only Q64 replay tests with synthetic HTTP, sampler, MTP and projection traces."""
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import replay23 as r
import test_launch22 as launcher
import test_probe23 as fixture
import test_stack_order22 as ordered


class Replay(unittest.TestCase):
    def setUp(self):
        case=fixture.TestLaunch()
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.root=case.root
        self.ctx=case.ctx
        _,self.source,pin=case.observed("Bobs")
        inputs=patch.dict(r.free.obs.fc.INPUTS,{65536:("input",pin,0)})
        inputs.start()
        self.addCleanup(inputs.stop)
        self.native,self.b=r.prepare(self.ctx,self.source)
        self.assertIsNot(self.native.mp,self.ctx.mp)
        self.assertEqual(self.b[0]["summary"]["vtc22"]["direct_calls"],192)
        case.ctx=self.native
        # The existing free fixture emits all 4 TP journals, first logits
        # and sparse projection rows. Add only the native replay API traces.
        with patch.object(case,"stage",self.stage),patch.object(
                r.p,"inspect",side_effect=lambda ctx,owner,role:r.inspect(ctx,owner)):
            self.a,self.owner,other=case.observed("Aobs")
        self.assertEqual(pin,other)

    def stage(self,ctx,role,flag):
        root=self.root/"mock-replay"/role
        root.mkdir(parents=True)
        plan,tree=r.expected(ctx,root,role,1)
        env,pins=ctx.mp.stage(ctx.h,root,plan["spec"])
        self.assertEqual((env,pins),(plan["plugin_env"],plan["plugin_hashes"]))
        self.assertEqual(plan["launcher_sha"],r.digest(r.__file__))
        self.assertEqual(set(pins),{"tw_wave.py","tw_observe.py","tw_capture.py"})
        self.assertEqual(env["VLLM_PLUGINS"],"ascend,q38_observe,q38_wave")
        self.assertEqual(pins["tw_observe.py"],r.p.OBSERVER)
        self.assertEqual((root/"site/tw_wave.py").read_bytes(),r.nat.render(ctx.keys))
        self.assertNotIn(self.source.name,(root/"site/tw_wave.py").read_text())
        r.base.q64.check_site(root,tree)
        launcher.emit(root/"ENTRY_PLAN.json",[plan])
        ordered.admission(root,pins["tw_wave.py"],ctx.keys,1056)
        return root

    def test_independent_comparison(self):
        out=r.compare(self.native,self.b,self.owner)
        self.assertFalse(out["replay_exact"])
        self.assertEqual(out["alignment"]["http"]["measured_exact"],31)
        self.assertEqual(out["initial"]["first_mismatch_keys"],["request-04"])
        self.assertEqual(out["alignment"]["measured_matches"]["draft"],16384)
        self.assertTrue(out["gates"]["layout"] and out["gates"]["events"])
        self.assertTrue(out["gates"]["first_hidden"])
        self.assertFalse(out["gates"]["first_logits"])
        self.assertTrue(out["gates"]["projection_same_before"])
        self.assertFalse(out["gates"]["projection_same_after"])
        evidence=out["logical_rows"]
        self.assertEqual(evidence["totals"]["total"],34*12)
        self.assertEqual(evidence["totals"]["changed_after_same_local"],34)
        self.assertEqual(evidence["requests"]["request-16"]["same_after"],[True]*11+[False])
        self.assertTrue(out["gates"]["gdn_coverage"] and out["gates"]["coverage"])
        with self.assertRaisesRegex(ValueError,"native Q64 only"):
            r.expected(self.native,Path("/plan/Bobs"),"Bobs",1)
        with self.assertRaisesRegex(ValueError,"independent replay"):
            r.inspect(self.native,self.source)

    def test_output_alone_does_not_pass(self):
        a,x,u=self.a
        b,y,v=self.b
        # Test each predicate in isolation on the already parsed synthetic arms.
        b["rows"][6]["ids"]=a["rows"][6]["ids"]
        y["records"]["request-04"]=x["records"]["request-04"]
        for uid in v:
            v[uid]["reduced"]=u[uid]["reduced"]
        self.assertTrue(r.compare(self.native,self.b,self.owner)["replay_exact"])
        v["request-07",0]["inputs"][2]="d"*64
        v["request-07",0]["local_sums"][0]="e"*64
        b["events"][2][1]=b["events"][2][1]._replace(draft="f"*64)
        b["summary"]["uncovered_rows"]=[7188]
        b["summary"]["vtc22"]["unverified_shape_layer_count"]=48
        out=r.compare(self.native,self.b,self.owner)
        self.assertTrue(out["gates"]["output"])
        for gate in ("coverage","gdn_coverage","events","projection_same_input","projection_same_before"):
            self.assertFalse(out["gates"][gate],gate)
        row=out["logical_rows"]["requests"]["request-07"]
        self.assertEqual(row["input_diff_ranks"][0],[2])
        self.assertEqual(row["before_diff_ranks"][0],[0])
        self.assertFalse(out["replay_exact"])

    def test_original_and_replay_reopened(self):
        queue=self.owner/"Aobs/q38_wave/core-102.jsonl"
        queue.write_bytes(queue.read_bytes().replace(b'"priority":0',b'"priority":2',1))
        with self.assertRaisesRegex(ValueError,"priority"):
            r.inspect(self.native,self.owner)
        path=self.source/"Bobs/q38_projection23/rank-3.jsonl"
        path.write_bytes(path.read_bytes().replace(b'"pid":8703',b'"pid":8704',1))
        with self.assertRaisesRegex(ValueError,"projection source"):
            r.prepare(self.ctx,self.source)

    def test_cli(self):
        helper=self.root/"window.json"
        def execute(action,extra=()):
            argv=["replay23.py",action,"--helpers",str(self.root),"--source",str(self.source),
                  "--frozen",str(helper),*extra]
            output=io.StringIO()
            with patch.object(sys,"argv",argv),patch.object(r.p,"setup",return_value=self.ctx), \
                    contextlib.redirect_stdout(output):
                if action=="audit":
                    with self.assertRaises(SystemExit) as exc:
                        r.main()
                    self.assertEqual(exc.exception.code,2)
                else:
                    r.main()
            return json.loads(output.getvalue()) if output.getvalue() else None
        self.ctx.env={}
        with patch.object(r.base.q64,"sha_env",return_value=self.ctx.env_sha):
            plan=execute("plan")
        self.assertEqual(plan["launcher"],r.digest(r.__file__))
        with patch.object(r,"run") as call:
            execute("run")
            call.assert_called_once()
            self.assertEqual(call.call_args.args[1],"Aobs")
        audit=execute("audit",("--owner",str(self.owner)))
        self.assertEqual(plan["binding"],audit["binding"])
        self.assertFalse(audit["numerical_gate_passed"] or audit["free_pair"] or audit["formal_performance"])


if __name__=="__main__":
    unittest.main()
