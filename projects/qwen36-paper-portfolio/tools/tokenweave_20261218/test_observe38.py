"""CPU entry tests, never a substitute for checking sealed NPU evidence."""
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

import observe38 as o
import test_proof38 as fx
import test_stack_order22 as ordered


class Staging(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fx.Verification.setUpClass()
        cls.addClassCleanup(fx.Verification.doClassCleanups)
        cls.site=fx.Verification.site

    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name).resolve()
        (root/"window.json").write_text("{}")
        ctx=ordered.Replay.context(NS(root=root,deploy=self.site),65536)
        ctx.prompts=[[i+1]*65536 for i in range(34)]
        ctx.prompt=o.z.OBS.token_hash(ctx.prompts[o.z.I])
        observer=o.render(o.p.blob(o.z.HERE/"tw_observe.py"),ctx.prompt)
        o.private(o.p.stage,render=lambda source:observer,OBSERVER=o.sha(observer),
                  stack=o.STACK)(ctx,self.site)
        ctx.prior=dict(verification_only=True,owner="fixture")
        self.ctx=ctx

    def test_free_arms(self):
        c=self.ctx
        for role in ("Aobs","Bobs"):
            root=c.scope/role
            root.mkdir()
            plan,tree=o.expected(c,root,role,1)
            env,pins=c.mp.stage(c.h,root,plan["spec"])
            self.assertEqual(pins,plan["plugin_hashes"])
            self.assertEqual(plan["launcher_sha"],o.digest(o.__file__))
            self.assertTrue(plan["free_admission"])
            self.assertNotIn("q38_wave",env["VLLM_PLUGINS"])
            self.assertEqual(set(pins),{"tw_observe.py","tw_capture.py"} |
                             (set(o.proof38.SITE) if role=="Bobs" else set()))
            if role=="Bobs":
                self.assertEqual(pins["tw_live.py"],o.proof38.LIVE)
                self.assertEqual(env["Q38_WEAVE_MODE"],"measure")
                self.assertEqual(plan["stack_verification"],c.prior)
            else:
                self.assertNotIn("Q38_WEAVE_DIR",env)
                self.assertIsNone(plan["stack_verification"])
            o.base.q64.check_site(root,tree)

    def test_replay_does_not_inject_candidate(self):
        c=self.ctx
        order=[0,1]+list(reversed(range(2,34)))
        sequence=[o.z.OBS.token_hash(c.prompts[i]) for i in order]
        summary=dict(plan_sha256="plan",layout_sha256="layout",
                     first_seen_worker=[o.z.OBS.fc.KEYS[i] for i in order[2:]])
        rows=[[[s,0,1,0]] for s in sequence]
        ref=((dict(layout=rows,summary=summary),{},{}),[])
        native,launcher,_=o.view(c,c.scope/"candidate-handle",ref,None)
        self.assertEqual(native.keys,sequence)
        root=c.scope/"Aobs"
        root.mkdir()
        plan,tree=launcher(native,root,"Aobs",1)
        env,pins=native.mp.stage(c.h,root,plan["spec"])
        self.assertEqual(set(pins),{"tw_observe.py","tw_capture.py","tw_wave.py"})
        self.assertEqual(env["VLLM_PLUGINS"],"ascend,q38_observe,q38_wave")
        self.assertFalse(plan["free_admission"])
        self.assertTrue(plan["ordered_api_only"])
        self.assertEqual(plan["launcher_sha"],o.digest(o.__file__))
        self.assertEqual((root/"site/tw_wave.py").read_bytes(),
                         o.native.legacy.nat.render(sequence))
        o.base.q64.check_site(root,tree)

    def test_missing_coverage_and_partial_score_rejected(self):
        counts=dict(http=dict(warm_exact=2,measured_exact=32))
        state=dict(committed_exact=True,ordered_exact=True)
        self.assertTrue(all(o.verdict(counts,state,True).values()))
        self.assertFalse(all(o.verdict(counts,state,False).values()))
        self.assertFalse(all(o.verdict(counts,dict(state,ordered_exact=False),True).values()))
        self.assertFalse(all(o.verdict(counts,dict(state,committed_exact=False),True).values()))
        counts["http"]["measured_exact"]=31
        self.assertFalse(all(o.verdict(counts,state,True).values()))


if __name__=="__main__":
    unittest.main()
