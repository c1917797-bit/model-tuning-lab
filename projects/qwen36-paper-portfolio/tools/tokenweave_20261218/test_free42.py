"""CPU-only Q32 first-arrival contracts. Synthetic IDs only."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import free42 as f
import test_q32native27 as previous
import test_q32free27 as old
import test_fan21 as fan


def fixture(number):
    arm,focus = previous.fixture(number)
    order = list(f.KEYS[2:])
    info = dict(owner=arm["summary"]["owner"], first_seen_worker=order,
                coverage=dict(prior_complete=True) if number==2 else None)
    return NS(arm=arm,focus=focus,info=info)


class Pair(unittest.TestCase):
    def setUp(self):
        self.a,self.b = fixture(1),fixture(2)

    def test_exact_is_diagnostic_and_absent_B_has_no_result(self):
        a = f.verdict(self.a)
        self.assertIsNone(a["comparison"])
        self.assertIsNone(a["Bobs"])
        out = f.verdict(self.a,self.b)
        self.assertEqual(out["audit_exit"],0)
        self.assertFalse(any(out[k] for k in ("formal","numerical_gate_passed","full_state_credit",
                                             "throughput_claim")))
        delta = out["comparison"]
        self.assertTrue(all(delta["gates"].values()))
        self.assertEqual(delta["matched_outputs"],17408)
        for key,n in (("warm_matches",1024),("measured_matches",16384)):
            self.assertEqual(delta["events"][key],dict.fromkeys(f.FIELDS,n))
        self.assertNotIn("a"*64,json.dumps(out))

    def test_changed_admission_or_event_fails_even_with_equal_tokens(self):
        order = self.b.info["first_seen_worker"]
        order[:2] = order[1::-1]
        self.b.arm["layout"][50] = -1
        events = self.b.arm["events"][3]
        events[2] = events[2]._replace(accepted=True)
        doc = f.verdict(self.a,self.b)
        self.assertEqual(doc["audit_exit"],2)
        pair = doc["comparison"]
        self.assertEqual(pair["first_worker_rank_difference"],1)
        self.assertEqual(pair["first_layout_step_difference"],51)
        self.assertTrue(pair["gates"]["output"])
        self.assertFalse(any(pair["gates"][k] for k in ("events","layout","worker_order")))
        self.assertEqual(pair["events"]["measured_matches"]["accepted"],16383)

    def test_changed_warmup_output_focus_and_unverified_coverage(self):
        self.b.arm["rows"][0]["ids"][0] = 1234567
        self.b.info["coverage"]["prior_complete"] = False
        self.b.focus[505]["hidden"] = "x"*64
        out = f.verdict(self.a,self.b)
        self.assertEqual(out["audit_exit"],2)
        pair = out["comparison"]
        self.assertEqual((pair["matched_outputs"],pair["matched_warmup"]),(17407,1023))
        self.assertFalse(any(pair["gates"][k] for k in (
            "output","prior_coverage","request20_sampled_state")))
        self.assertEqual(pair["request20"]["observed_without_context_gate"]["hidden"]["first"],506)
        self.assertNotIn("1234567",json.dumps(out))

    def test_first_appearance_uses_workers_not_submissions(self):
        prompts = [[i] for i in range(34)]
        arm = self.a.arm
        raw = [[f.OBS.token_hash(p),0,1,0] for p in prompts]
        arm["layout"] = [[raw[0]],[raw[1]],[raw[3],raw[2]],raw[2:]]
        f.annotate(arm,prompts)
        self.assertEqual(arm["summary"]["first_seen_worker"][:2],["request-01","request-00"])
        self.assertEqual(arm["summary"]["http_submit_order"],f.KEYS[2:])
        arm["layout"][-1].pop()
        with self.assertRaises(ValueError):
            f.annotate(arm,prompts)

    def test_seal_rebuild_and_reject_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h = root/"helpers"
            h.mkdir()
            ctx = NS(scope=root,baseline="old",env_sha="env",sources42={"x":"p"},
                     prompts=[[0]],rendered={"tw_observe.py":"observer"})
            self.b.arm["rows"][2]["ids"][-1] = 8
            def record(role,arm):
                owner = root/("tw42-"+role+".test")
                owner.mkdir()
                arm.info.update(owner=owner.name)
                (owner/"exit_code").write_text("0")
                (owner/"SHA256SUMS").write_text(f.digest(owner/"exit_code")+"  exit_code\n")
                f.path(role,"start").write_bytes(f.start(ctx,role,owner))
                return owner
            with patch.object(f,"HERE",h),patch.object(f,"setup",return_value=ctx),patch.object(
                f,"observed",side_effect=lambda c,o,r: self.a if r=="Aobs" else self.b):
                a = record("Aobs",self.a)
                b = record("Bobs",self.b)
                f.finalize(h,ctx,"Aobs",a)
                first = f.finalize(h,ctx,"Bobs",b)
                self.assertEqual(first["report"]["audit_exit"],2)
                self.assertEqual(first,f.finalize(h,ctx,"Bobs"))
                with self.assertRaises(ValueError):
                    f.once(f.path("Aobs","json"),b"other")
                (a/"extra").write_text("not sealed")
                with self.assertRaises(ValueError):
                    f.finalize(h,ctx,"Bobs")


class Staging(unittest.TestCase):
    def test_sources(self):
        self.assertEqual(f.sources(f.q.HERE)["free42.py"],f.digest(f.__file__))
        with patch.object(f,"TRANSPORT","wrong"):
            with self.assertRaises(ValueError):
                f.sources(f.q.HERE)

    def test_both_real_sites_and_absence_of_api_order_controls(self):
        old.Launch.setUp(self)
        for role in ("Aobs","Bobs"):
            ctx = old.old.old.Replay.context(self,32768)
            ctx.h.BASE = f.OBS.fc.BASE
            ctx.pins = {"timed_c32_client":f.pump.identity()["wire"]}
            ctx.prompts = [[i]*32768 for i in range(34)]
            ctx.sources42 = {"test":True}
            ctx.prior = {"verification_only":True} if role=="Bobs" else None
            with patch.object(f.base,"setup",return_value=ctx):
                ctx = f.q.setup(self.d/"pressure02",role)
            plan,_ = f.expected(ctx,Path("/plan")/role,role,1)
            self.assertTrue(plan["free_admission"])
            self.assertEqual(plan["launcher_sha"],f.digest(f.__file__))
            self.assertEqual(plan["ingress41"],f.pump.identity())
            self.assertNotIn("tw_wave.py",plan["plugin_hashes"])
            self.assertEqual("tw_live.py" in plan["plugin_hashes"],role=="Bobs")

    def test_original_q32_collector_keeps_barrier_warmups_and_metrics(self):
        helper = f.q.HERE.parent/"q38_monthly_20261218"/"run_arm.py"
        run = f.base.q64.load(helper,"21def963bddbedab6134fd450ff7424821be313f0b916c189346a7a5232ab237")
        wire = NS(opener=fan.opener,request_case=fan.request_case,Metrics=fan.Metrics,
                  Deadline=lambda *_:NS(remaining=lambda:10))
        probe = NS(load_transport=lambda:(wire,None))
        original = probe.load_transport
        plan = dict(arm="Aobs",ingress41=f.pump.identity(),
                    pins=dict(timed_c32_client=f.pump.identity()["wire"]),
                    free_admission=True,formal_comparison=False,diagnostic_only=True,
                    simultaneous=True,plugin_hashes={},plugin_env=dict(VLLM_PLUGINS=run.BASE+",q38_observe"))
        server = fan.Loopback(("127.0.0.1",0),fan.Handler)
        server.received,server.lock = [],threading.Lock()
        server.all_received,server.writes_recorded = threading.Barrier(32),threading.Event()
        server.writes_recorded.set()
        thread = threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,{"audit_probe":probe}):
                root = Path(tmp)/"Aobs"
                root.mkdir()
                run.write(root/"ENTRY_PLAN.json",plan)
                call = f.collector(run.collect,probe,wire,None)
                out = root/"client"
                call(f"http://127.0.0.1:{server.server_port}",
                     [json.dumps({"synthetic":k}).encode() for k in f.KEYS],out,10)
                trace = f.read(out/"INGRESS41.json")
                doc = f.read(out/"CLIENT_RESULT.json")
                self.assertIs(probe.load_transport,original)
                self.assertEqual(len(server.received),34)
                self.assertEqual(doc["arm"],"Aobs")
                self.assertEqual(len(doc["warmups"]),2)
                self.assertEqual(f.pump.audit(trace,doc["release_ns"],doc["measured"],
                                              server.server_port)["sockets"],32)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(5)


if __name__=="__main__":
    unittest.main()
