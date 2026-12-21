"""Local-only fixtures for Q64 C replay. No device or live verification credit."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import long26_order as q
import test_long26 as fx
import test_stack_order22 as ordered
from test_vtc22_audit import emit
from vtc22_coverage import rows,blob


class Prior(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fx.Coverage.setUpClass()
        cls.addClassCleanup(fx.Coverage.doClassCleanups)

    def setUp(self):
        fixture=fx.Coverage()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        dep=fx.Deployment()
        dep.setUp()
        self.addCleanup(dep.doCleanups)
        self.d,self.doc=dep.target,dep.doc
        self.h=self.d.parent/"pressure02"
        self.h.mkdir()
        self.frozen=self.h/"frozen.json"
        self.frozen.write_bytes(b"[]")
        self.ctx=NS(scope=fixture.owner.parent)
        self.owner=fixture.service(fixture.fx,q.TAG+".mock",None,7168)
        self.assertEqual(self.doc["manifest_sha256"],q.MANIFEST)
        policy=q.old.g.guard.allowed
        def historical(owner,layout=None):
            return policy(owner,fixture.layout)
        guard=patch.object(q.old.g.guard,"allowed",historical)
        guard.start()
        self.addCleanup(guard.stop)
        self.listing=self.d/(self.owner.name+".evidence")
        self.listing.write_bytes(b"test-only manifest\n")
        source=dict(wrapper_sha256=q.SOURCES[q.BUDGET],manifest_sha256=q.MANIFEST)
        budget=dict(owner=self.owner.name,source=source)
        self.report=dict(q.s.read(self.owner/"report.json"),verify_budget=budget,
                         manifest_sha256=q.digest(self.listing))
        self.plan=dict(proposed_verify_budget=source,plugin_hashes=q.m.SITE,
                       caller_env_matches_A=True,native=self.report["A"])
        emit(self.owner/"candidate/Q64_VERIFY_BUDGET.json",[budget])
        self.save(".json",self.report)
        self.save("-plan.json",self.plan)
        self.save("-http-exit",2)
        self.save("-coverage-exit",0)
        self.save("-extra.json",q.m.proof(self.owner,self.d,self.doc))
        projection=q.m.projection(self.owner,self.file(".json"))
        self.save("-projection.json",projection)
        self.save("-vtc.json",fixture.fx.case.audit.inspect(self.owner,projection,"verify"))
        self.coverage=q.m.coverage(self.owner,self.file(".json"),self.file("-vtc.json"))
        self.save("-coverage.json",self.coverage)
        self.pin=q.digest(self.file("-coverage.json"))
        self.calls=[]
        # Mock only the two independent budget CLI reads. The sealed bundles,
        # four projection and four VTC worker traces use the real validators.
        def budget_cli(argv,**kwargs):
            self.calls.append(argv)
            self.assertEqual(Path(argv[2]),q.BUDGET)
            self.assertEqual(kwargs["cwd"],self.d)
            self.assertEqual(argv[argv.index("--manifest-sha256")+1],q.MANIFEST)
            self.assertNotIn("--legacy",argv)
            if argv[3]=="plan":
                self.assertNotIn("--owner",argv)
                return NS(returncode=0,stdout=q.encoded(self.plan))
            self.assertEqual(argv[3],"audit")
            self.assertEqual(argv[-2:],["--owner",str(self.owner)])
            return NS(returncode=2,stdout=q.encoded(self.report))
        cli=patch.object(q.subprocess,"run",budget_cli)
        cli.start()
        self.addCleanup(cli.stop)

    def file(self,suffix):
        return self.d/(q.TAG+suffix)

    def save(self,suffix,data):
        self.file(suffix).write_bytes(q.encoded(data))

    def bind(self,pin=None):
        return q.bind(self.ctx,self.h,self.frozen,pin or self.pin,self.doc)

    def test_guard_and_current_receipts(self):
        receipts=self.bind()
        self.assertEqual([x[3] for x in self.calls],["plan","audit"])
        stats,events,calls,pairs=receipts(self.owner/"candidate/q38_weave","verify")
        self.assertEqual(stats["verified_calls"],4*48)
        self.assertEqual(stats["fallback_per_rank"],dict(layout=48,unverified_shape=96))
        self.assertEqual(self.ctx.prior["verify_steps"],len(calls))
        self.assertEqual(self.ctx.covered,pairs)
        self.assertEqual(self.ctx.prior["verified_shape_layers"],48)
        self.assertFalse(self.ctx.prior["numerical_credit_for_fallback"])
        self.assertEqual(self.ctx.prior["verify_measured_exact"],6)
        self.assertFalse(events[-1]["hits"])

    def test_refuse_substitution(self):
        with self.assertRaisesRegex(ValueError,"pin mismatch"):
            self.bind("0"*64)
        self.assertEqual(self.calls,[])
        self.save("-coverage.json",dict(self.coverage,owner="../tw26-lv.mock"))
        with self.assertRaisesRegex(ValueError,"wrong verification"):
            self.bind(q.digest(self.file("-coverage.json")))
        self.save("-coverage.json",self.coverage)
        for suffix in ("-projection.json","-extra.json","-plan.json",".json","-vtc.json",
                       "-http-exit","-coverage-exit"):
            path=self.file(suffix)
            before=blob(path)
            path.write_bytes(b"99\n" if suffix.endswith("-exit") else b"{}\n")
            with self.subTest(suffix=suffix),self.assertRaises((ValueError,KeyError)):
                self.bind()
            path.write_bytes(before)
        self.listing.write_bytes(b"different manifest\n")
        with self.assertRaisesRegex(ValueError,"baseline mismatch"):
            self.bind()

    def test_prior_worker_and_shape_tamper(self):
        with self.assertRaisesRegex(ValueError,"wrong guard policy"):
            q.checked_receipts(q.m.guard.ALLOWED-{(2,7168,0,2)}|{(20,4480,0,20)})
        trace=self.owner/"candidate/q38_weave"
        rank=trace/"rank-3.jsonl"
        before=blob(rank)
        for change in (dict(core=q.old.g.SITE["tw_lean.py"]),dict(verify=False)):
            data=rows(before)
            data[0].update(change)
            emit(rank,data)
            with self.assertRaises(ValueError):
                self.bind()
        rank.write_bytes(before)
        vtc=trace/"vtc22/vtc22-1.jsonl"
        data=rows(blob(vtc))
        data[-1].update(hits=data[-1]["calls"],checked=48,fallback={})
        emit(vtc,data)
        with self.assertRaises(ValueError):
            self.bind()

    def test_site_and_observer_scope(self):
        ctx=ordered.Replay.context(NS(root=self.d.parent,deploy=self.d),65536)
        ctx.scope=self.ctx.scope
        emit(ctx.scope/"window.json",[{}])
        ctx.env={}
        ctx.env_sha=q.base.q64.sha_env(ctx.env)
        ctx.prompts=[[i] for i in range(34)]
        keys=list(map(q.s.nat.tw_wave.content,ctx.prompts))
        arm=dict(layout=[[(k,)] for k in keys],summary=dict(owner=q.old.RA,
                 plan_sha256="plan",layout_sha256="layout",trace_sha256="trace",sse_set_sha256="sse"))
        with patch.object(q.old,"reopen_native",return_value=((arm,1,{}),keys,ctx)), \
             patch.object(q,"historical",return_value=dict(ready=True)):
            ctx,_,_=q.setup(self.h,self.frozen,self.pin)
        self.assertEqual(ctx.binding["source"],q.old.RA)
        self.assertEqual(ctx.binding["stack"],q.MANIFEST)
        self.assertEqual(ctx.rendered["tw_observe.py"],q.p.OBSERVER)
        root=ctx.scope/"replay"/"Bobs"
        root.mkdir(parents=True)
        plan,tree=q.expected(ctx,root,"Bobs",1)
        env,pins=ctx.mp.stage(ctx.h,root,plan["spec"])
        self.assertEqual((env,pins),(plan["plugin_env"],plan["plugin_hashes"]))
        q.base.q64.check_site(root,tree)
        self.assertEqual(plan["launcher_sha"],q.digest(q.__file__))
        self.assertEqual(plan["stack_verification"],ctx.prior)
        self.assertEqual(plan["plugin_env"]["Q38_WEAVE_MODE"],"measure")
        self.assertEqual(plan["plugin_env"]["Q38_OBSERVE_LENGTH"],"65536")
        self.assertFalse(plan["free_admission"])
        self.assertEqual(pins["tw_lean.py"],q.m.LEAN)
        self.assertEqual(pins["vtc22.py"],q.old.g.SITE["vtc22.py"])


class Gates(unittest.TestCase):
    def test_geometry_and_layers(self):
        rejected=[dict(shape=list(map(int,key.split(","))),hits=list(range(48)))
                  for key in q.old.REQUIRED]
        events=rejected+[dict(shape=[2,7168,0,2],hits=[4,5]),dict(shape=None,hits=[])]
        prior=dict(selected_rows=[7170])
        pairs={("2,7168,0,2",4),("2,7168,0,2",5)}
        self.assertTrue(q.preflight(prior,pairs,events,[7170])["ready"])
        gaps=q.preflight(prior,pairs-{("2,7168,0,2",4)},events,[7170,7172])
        self.assertEqual(gaps["missing_shape_layers"],[("2,7168,0,2",4)])
        self.assertEqual(gaps["missing_projection_rows"],[7172])
        with patch.object(q,"_run") as call,self.assertRaisesRegex(ValueError,"incomplete"):
            q.run(NS(prior=dict(historical=gaps)))
        call.assert_not_called()
        with self.assertRaisesRegex(ValueError,"historical write"):
            q.preflight(prior,pairs,events[1:],[7170])

    def test_inherited_rejection_and_gate(self):
        def replay(output=True,rejected=q.old.REQUIRED,drift=False,n=96):
            arm=dict(first=["x"],dispatched=["y" if drift else "x"])
            result=dict(gates=dict(output=output),vtc22=dict(fallback_per_rank={"unverified_shape":n}))
            with patch.dict(q.compare.__globals__,guarded=lambda *a:((arm,None,None),rejected)), \
                 patch.object(q.old.replay,"compare",lambda *a:result):
                return q.compare(NS(keys=["a","b","x"]),None,None,None)["replay_exact"]
        self.assertTrue(replay())
        self.assertFalse(replay(output=False))
        self.assertFalse(replay(rejected={"20,4480,0,20":96}))
        self.assertFalse(replay(drift=True))
        self.assertFalse(replay(n=144))


if __name__=="__main__":
    unittest.main()
