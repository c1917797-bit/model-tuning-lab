"""CPU-only process races, settlement and coordinator integration. No model or accelerator."""

from copy import deepcopy
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_ascend_settlement as billing
    import switch_cycle_engine_cases as fx
    import switch_cycle_profile_cases as profiles

digest = billing.digest


def _grant(**updates):
    return dict(
        dict(
            schema="switch-ascend-grant/v1",
            scope="cpu_test",
            allocation_sha256=digest("one"),
            review_sha256=digest("review"),
            hardware_sha256=digest("host"),
            resources=[0],
            limit_ns=10**15,
            expires_unix_ns=time.time_ns() + 600 * 10**9,
        ),
        **updates,
    )


class TestCoordinator(unittest.TestCase):
    def test_real_clock_funded_screen_and_reprofile(self):
        helper = fx.EngineCycle
        helper.setUpClass()
        self.addCleanup(helper.doClassCleanups)
        host = helper()
        host.setUp()
        self.addCleanup(host.doCleanups)
        host.inputs = deepcopy(host.inputs)
        case = host.inputs["case"]
        case["price"]["reprofile_s"] = 1
        review = host.inputs["review"]
        review["case_sha256"] = digest(case)
        host.inputs["review_sha256"] = digest(review)
        grant = _grant(
            resources=list(range(4)),
            hardware_sha256=review["hardware_sha256"],
            review_sha256=digest(review),
        )
        meter = billing.Settlement(
            host.root, grant=grant, grant_sha256=digest(grant), approve=host.authorize
        )
        host.authorize = meter.authorize
        host.audit = meter.observe
        host.after_baseline = meter.after_baseline
        host.settle_screen = meter.settle_screen
        host.settle_reprofile = meter.settle_reprofile
        profile, activate = host.open_profile, host.activate
        host.open_profile = lambda sid, cfg: meter.profile(profile(sid, cfg), sid)
        host.activate = lambda *args: meter.screen(activate, *args)
        book = fx.cycle.dispatch.prepare(**host.inputs)["reserves"]
        allocation = meter.allocation_for(book)
        real = fx.cycle.joint.evidence._batch

        def controlled(stream, sid, *args):
            data = real(stream, sid, *args)
            # Only the screening score is controlled. The enclosing lease, activation
            # windows and release samples come from unmodified monotonic clocks.
            scale = 2 if host.activations[sid] == "control" else 1
            time.sleep(0.008)
            for row in data:
                row.update(first_ms=scale, last_ms=scale * 2, end_ms=scale * 3)
            return data

        with patch.object(fx.cycle.joint.evidence, "_batch", controlled):
            result = host.invoke(diagnostic_only=True, allocation=allocation)
        self.assertEqual(result["action"], "diagnostic_only", result.get("action"))
        self.assertTrue(result["steps"][0]["profile_change"])
        self.assertEqual(
            set(meter.report()["by_purpose_card_ns"]), {"baseline", "screen", "reprofile"}
        )
        self.assertTrue(all(x > 0 for x in meter.report()["by_purpose_card_ns"].values()))
        self.assertFalse(meter.report()["pending"])
        restored = billing.Settlement(
            host.root,
            grant=grant,
            grant_sha256=digest(grant),
            approve=self.fail,
            allocation=allocation,
        )
        self.assertEqual(restored.report(), meter.report())


class FailedReprofile(unittest.TestCase):
    """Local source files and observed monotonic leases, with no accelerator imports."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.grant = _grant(resources=[0, 1])
        m = self.meter = self.open()
        self.allocation = m.allocation_for({})
        cfg = self.cfg = dict(tp=1, pp=1, dp=2, mtp=0, prefix_cache=0, graph=0)
        control = dict(cfg, graph=1)
        self.req = dict(
            step=0,
            screen_prefix_sha256=self.allocation[1],
            treatment=cfg,
            control=control,
            candidate=digest(cfg),
        )
        self.auth = dict(
            action="screen_and_reprofile",
            run_id="first",
            request_sha256=digest(self.req),
            review_sha256=self.grant["review_sha256"],
            previous_sha256=digest("head"),
            header_sha256=digest("header"),
            profile_sha256=digest("profile"),
            timeout_s=30,
        )
        m.authorize(self.auth)

        @contextmanager
        def screen(name, settings, sid):
            proof = dict(
                arm=name,
                activation=settings,
                sample_id=sid,
                runtime_sha256=profiles.IDENTITY,
                rank_proofs={str(i): digest([sid, i]) for i in range(2)},
            )
            yield proof
            proof["released"] = True

        pairs = []
        for i in range(4):
            pair = []
            order = [("control", control), (digest(cfg), cfg)]
            for name, settings in order if i % 2 == 0 else reversed(order):
                with m.screen(screen, name, settings, digest([name, i])) as proof:
                    pair.append(proof)
            pairs.append(pair)
        self.stream = dict(
            scope="offline",
            protocol="joint-stream/v1",
            request_sha256=digest(self.req),
            candidate=digest(cfg),
            cells=[dict(pairs=pairs)],
        )
        self.source, _ = m.settle_screen(self.req, self.stream)

    def open(self, **kw):
        return billing.Settlement(
            self.root, grant=self.grant, grant_sha256=digest(self.grant), approve=digest, **kw
        )

    def capture(self, m, run, *, failed=False, overlap=False):
        session = m.profile(profiles.Session(run, self.cfg), run)
        session.launch()
        session.state()
        ranks = [w.state() for w in session.workers()]
        exits = [w.release() for w in session.workers()] + [session.release()]
        event = dict(run_id=run, activations=ranks, releases=exits, exports=[])
        r = billing.recovery
        rp = r.incident.collector_api
        plan = rp._protocol(run, profiles.IDENTITY, digest(self.cfg), 2, 2, 1, 4)
        report = dict(
            schema="switch-reprofile/v1",
            status="failed",
            stage="warmup",
            plan=plan,
            error_type="ValueError",
            completed_steps=0,
            deployment_permitted=False,
        )
        if overlap:
            prompts = [dict(tokens=2, sha256=digest([i])) for i in range(2)]
            rows, windows = [], []
            for i, a in enumerate(ranks):
                a.update(device=0, worker_sha256=digest(["worker", i]))
                rows.append(
                    dict(
                        rank=i,
                        replica=i,
                        local_rank=0,
                        device=0,
                        physical=i,
                        activation_sha256=a["activation_sha256"],
                        worker_sha256=a["worker_sha256"],
                    )
                )
                windows.append(
                    dict(
                        rank=i,
                        device=0,
                        tokens=2,
                        run_id=run,
                        phase="warmup",
                        start_ns=20 * i + 1,
                        end_ns=20 * i + 10,
                        step=0,
                    )
                )
            layout = dict(
                settings=self.cfg,
                ranks=rows,
                prompts=prompts,
                inputs_sha256=[digest([p["sha256"]]) for p in prompts],
                resources=[0, 1],
                clock_sha256=profiles.CLOCK,
                lease_sha256=digest(m.active),
                grant_sha256=m.pin,
            )
            report["overlap_failure"] = dict(
                schema=rp.OVERLAP_SCHEMA,
                reason="cross_replica_skew",
                layout=layout,
                plan_sha256=digest(plan),
                windows=[windows],
            )
            event.update(layout=layout, overlap_failure_sha256=digest(report["overlap_failure"]))
        if not failed:
            event.update(
                after_profile_sha256=digest("after"),
                exports=[
                    dict(
                        run_id=run,
                        rank=i,
                        activation_sha256=row["activation_sha256"],
                        closed=True,
                        csv_sha256=digest(["csv", run, i]),
                    )
                    for i, row in enumerate(ranks)
                ],
            )
        m.observe(event)
        if not failed:
            return
        report["receipt_sha256"] = digest(report)
        folder = self.root / run
        (folder / "after").mkdir(parents=True)
        incident = r.incident.build(
            self.req, r.raw(self.stream), run, "decode", "collect", "ValueError", True, report
        )
        for name, data in (
            ("stream", dict(self.stream, reprofile_pending=True)),
            ("request", self.req),
            ("after/receipt", report),
            ("reprofile-incident", incident),
            ("reprofile-start", r.mark(self.req, self.stream, run, "decode", digest(self.source))),
        ):
            (folder / (name + ".json")).write_text(json.dumps(data), encoding="utf-8")
        return folder, incident

    def retry(self, m, *, overlap=False, name="second"):
        folder, incident = self.capture(m, self.auth["run_id"], failed=True, overlap=overlap)
        charged = m.report()["settled_card_ns"]
        args = folder, self.req, self.source, self.auth
        closed, event = m.failed_reprofile(*args)
        self.assertEqual(charged, m.report()["settled_card_ns"])
        self.assertIsNone(m.child)
        with self.assertRaises(ValueError):
            m.failed_reprofile(*args)
        billing.verify_failure(event, closed, incident, self.auth, grant=self.grant)
        source = self.source
        attempt = digest(m.state["source"]["leases"][-1]["reprofile_failures"][-1])
        review = dict(
            attempt_sha256=attempt,
            review_sha256=digest(["independent", attempt]),
            allow_retry=True,
            reviewed_ns=time.perf_counter_ns(),
        )
        self.source, self.stream, pin = billing.recovery.recover(
            folder, source, digest(source), closed, digest(closed), review
        )
        return dict(
            self.auth,
            action="reprofile_only",
            run_id=name,
            phase="decode",
            attempt_sha256=pin,
            failure_review=review,
            source_sha256=digest(self.source),
            receipt_sha256=digest(self.stream),
        )

    def test_crash_after_close_or_after_registration_replays_only_the_durable_tail(self):
        m = self.meter
        folder, _ = self.capture(m, "first", failed=True, overlap=True)
        event = deepcopy(m.profile_event)
        audit = self.root / "audit"
        audit.mkdir(mode=0o700)
        path = audit / (digest(event) + ".json")
        args = folder, self.req, self.allocation[0], self.auth["previous_sha256"]
        restarted = self.open(allocation=self.allocation)
        spent = restarted.report()["settled_card_ns"]
        head = restarted.head
        with self.assertRaises(ValueError):
            restarted.recover_failed_reprofile(*args, audit_root=audit)
        fx.cycle._record(path, dict(event, exports=["different"]))
        with self.assertRaises(ValueError):
            restarted.recover_failed_reprofile(*args, audit_root=audit)
        path.write_bytes(json.dumps(event, sort_keys=True).encode())
        for bad in (
            (folder, self.req, self.source, args[-1]),
            (folder, self.req, args[2], digest("foreign head")),
            (folder, dict(self.req, step=1), *args[2:]),
        ):
            with self.assertRaises(ValueError):
                restarted.recover_failed_reprofile(*bad, audit_root=audit)
        self.assertEqual(self.open().head, head)
        result = restarted.recover_failed_reprofile(*args, audit_root=audit)
        self.assertEqual(result["event"], event)
        self.assertEqual(result["authorization"], self.auth)
        self.assertEqual(result["screen"], self.source["leases"][-1])
        self.assertEqual(result["closed"]["lease_sha256"], m.child["lease_sha256"])
        self.assertTrue(billing.recovery.waiting(restarted.state["source"]["leases"][-1]))
        self.assertNotEqual(head, restarted.head)
        again = self.open(allocation=self.allocation)
        self.assertEqual(again.recover_failed_reprofile(*args, audit_root=audit), result)
        self.assertEqual(again.head, restarted.head)
        self.assertEqual(again.report()["settled_card_ns"], spent)
        self.assertEqual(again.report()["settlements"], 2)

    def test_signed_retry_survives_restart_but_never_opens_a_second_screen_or_child(self):
        m = self.meter
        auth = self.retry(m)
        args = auth["request_sha256"], auth["previous_sha256"]
        self.assertIsNone(m.pending_reprofile_retry(*args))
        self.assertEqual(m.authorize(auth), digest(auth))
        fresh = self.open(allocation=self.allocation)
        fresh.approve = self.fail
        saved = fresh.pending_reprofile_retry(*args)
        self.assertEqual(saved, auth)
        saved["run_id"] = "other"
        with self.assertRaises(ValueError):
            fresh.authorize(saved)
        with self.assertRaises(ValueError):
            fresh.pending_reprofile_retry(args[0], digest("foreign head"))
        self.assertEqual(fresh.authorize(auth), digest(auth))
        self.assertEqual(fresh.head, m.head)
        self.assertEqual(fresh.report()["settlements"], 2)
        with self.assertRaises(ValueError):
            fresh._start("screen", "repeat")
        folder, _ = self.capture(fresh, auth["run_id"], failed=True, overlap=True)
        again = self.open(allocation=self.allocation)
        self.assertIsNone(again.pending_reprofile_retry(*args))
        with self.assertRaises(ValueError):
            again.authorize(auth)
        result = again.recover_failed_reprofile(folder, self.req, self.source, args[1])
        self.assertIsNone(result["screen"])
        self.assertEqual(result["authorization"], auth)
        self.assertEqual(again.report()["settlements"], 3)
        self.assertEqual(len(again.state["source"]["leases"][-1]["reprofile_failures"]), 2)

    def test_unsettled_reprofile_cannot_be_recovered_or_started_twice(self):
        m = self.meter
        auth = self.retry(m)
        m.authorize(auth)
        m._start("reprofile", auth["run_id"])
        other = self.open(allocation=self.allocation)
        with self.assertRaises(ValueError):
            other.pending_reprofile_retry(auth["request_sha256"], auth["previous_sha256"])
        with self.assertRaises(ValueError):
            other.recover_failed_reprofile(
                self.root, self.req, self.source, auth["previous_sha256"]
            )
        self.assertTrue(other.report()["pending"])
        m.abort()
        with self.assertRaises(ValueError):
            self.open(allocation=self.allocation)

    def test_signed_retry_requires_the_same_private_exit_archive_and_unexpired_head(self):
        auth = self.retry(self.meter, overlap=True)
        self.meter.authorize(auth)
        m = self.open(allocation=self.allocation)
        m.approve = self.fail
        audit = self.root / "audit"
        audit.mkdir(mode=0o700)
        m.audit_root = audit
        args = auth["request_sha256"], auth["previous_sha256"]
        event = m.state["reprofile_retry"]["exit"]["event"]
        path = audit / (digest(event) + ".json")
        with self.assertRaisesRegex(ValueError, "exit audit"):
            m.authorize(auth)
        fx.cycle._record(path, event)
        with patch.object(time, "time_ns", return_value=self.grant["expires_unix_ns"]):
            with self.assertRaisesRegex(ValueError, "expired"):
                m.pending_reprofile_retry(*args)
        self.assertEqual(m.pending_reprofile_retry(*args), auth)
        # A newer durable journal record cannot resurrect a prior approval.
        m._save()
        with self.assertRaisesRegex(ValueError, "stale"):
            m.authorize(auth)

    def test_existing_decision_or_missing_original_keeps_exit_unregistered(self):
        m = self.meter
        folder, _ = self.capture(m, "first", failed=True)
        fresh = self.open(allocation=self.allocation)
        args = folder, self.req, self.allocation[0], self.auth["previous_sha256"]
        start = folder / "reprofile-start.json"
        raw = start.read_bytes()
        start.write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            fresh.recover_failed_reprofile(*args)
        start.write_bytes(raw)
        (folder / "paired.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            fresh.recover_failed_reprofile(*args)
        with self.assertRaisesRegex(ValueError, "reconciliation"):
            fresh.authorize(self.auth)
        self.assertEqual(self.open().head, m.head)

    def test_paid_retry_never_screens_again_and_registers_each_failure_once(self):
        auth = self.retry(self.meter, overlap=True)
        m = self.open(allocation=self.allocation)
        self.assertEqual(m.authorize(auth), digest(auth))
        with self.assertRaises(ValueError):
            m._start("screen", "repeat")
        with self.assertRaisesRegex(ValueError, "wrong execution purpose"):
            m._start("reprofile_only", "repeat")
        self.auth = auth
        later = self.retry(m, name="third")
        self.assertEqual(m.authorize(later), digest(later))
        self.capture(m, "third")
        with self.assertRaises(ValueError):
            m.authorize(later)
        receipt = dict(self.stream, reprofile_phase="decode", after_profile_sha256=digest("after"))
        with self.assertRaises(ValueError):
            m.settle_reprofile(self.req, dict(receipt, reprofile_phase="prefill"))
        source, pin = m.settle_reprofile(self.req, receipt)
        self.assertEqual(pin, digest(self.open().state["source"]))
        self.assertEqual(len(source["leases"][-1]["reprofile_failures"]), 2)
        self.assertEqual(m.report()["settlements"], 4)
        spec = dict(hardware_sha256=self.grant["hardware_sha256"], devices=2)
        plan = dict(scope="fixture", arms=dict(new_native=spec))
        payload = dict(plan=plan, decision={}, price={}, limit_ns=10**11)
        m.authorize(
            dict(
                action="open_register",
                limit_ns=payload["limit_ns"],
                plan_sha256=digest(plan),
                decision_sha256=digest({}),
                review_sha256=self.grant["review_sha256"],
            )
        )
        with patch.object(
            billing.budget, "account", return_value=dict(eligible_for_review=True, outstanding_ns=1)
        ):
            slots = m.register(payload)["task_manifest"]["leases"]
        self.assertEqual(slots, [billing._slot(r["lease"], "screen") for r in m.state["closed"]])
        self.assertEqual(
            sum((s["end_ns"] - s["start_ns"]) * s["devices"] for s in slots),
            m.report()["settled_card_ns"],
        )

    def test_review_bound_to_charge_clock_attempt_request_and_independent_approval(self):
        m = self.meter
        auth = self.retry(m)
        head = m.head
        for change in (
            dict(run_id="first"),
            dict(phase="prefill"),
            dict(attempt_sha256=digest("other")),
            dict(request_sha256=digest("other")),
            dict(source_sha256=digest("other")),
            dict(failure_review=dict(auth["failure_review"], allow_retry=False)),
            dict(failure_review=dict(auth["failure_review"], reviewed_ns=1)),
            dict(failure_review=dict(auth["failure_review"], reviewed_ns=time.time_ns())),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                m.authorize(dict(auth, **change))
        with self.assertRaises(ValueError):
            m.authorize(self.auth)
        m.approve = lambda _: digest("denied")
        with self.assertRaisesRegex(ValueError, "unapproved"):
            m.authorize(auth)
        self.assertEqual(head, self.open().head)
        self.assertTrue(billing.recovery.waiting(m.state["source"]["leases"][-1]))

    def test_release_lease_event_and_overlap_are_not_interchangeable(self):
        m = self.meter
        folder, incident = self.capture(m, "first", failed=True, overlap=True)
        with self.assertRaises(ValueError):
            self.open(allocation=self.allocation).failed_reprofile(
                folder, self.req, self.source, self.auth
            )
        with self.assertRaises(ValueError):
            m.failed_reprofile(folder, self.req, dict(self.source, leases=[]), self.auth)
        with self.assertRaises(ValueError):
            m.failed_reprofile(folder, self.req, self.source, dict(self.auth, timeout_s=20))
        saved = deepcopy(m.profile_event)
        m.profile_event["exports"].append("drift")
        with self.assertRaises(ValueError):
            m.failed_reprofile(folder, self.req, self.source, self.auth)
        m.profile_event = saved
        closed, event = m.failed_reprofile(folder, self.req, self.source, self.auth)
        for change in (
            lambda x: x.pop("overlap_failure_sha256"),
            lambda x: x.update(run_id="other"),
            lambda x: x["layout"].update(lease_sha256=digest("wrong")),
            lambda x: x["releases"][-1].update(released=False),
            lambda x: x["activations"][0].update(rank=1),
        ):
            bad = deepcopy(event)
            change(bad)
            resealed = dict(
                closed,
                release_sha256=digest([closed["lease_sha256"], digest(bad), closed["end_ns"]]),
            )
            with self.subTest(change=change), self.assertRaises(ValueError):
                billing.verify_failure(bad, resealed, incident, self.auth, grant=self.grant)
        with self.assertRaises(ValueError):
            billing.verify_failure(
                event, closed, incident, self.auth, grant=dict(self.grant, resources=[1, 0])
            )


class TestLeases(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.grant = _grant()

    def open(self, grant=None, approve=digest):
        g = grant or self.grant
        return billing.Settlement(self.root, grant=g, grant_sha256=digest(g), approve=approve)

    def test_real_process_exclusion_and_release(self):
        m = self.open()
        code = """
import sys,json,time
sys.path.insert(0,sys.argv[1])
import switch_ascend_lease as meter
g=json.loads(sys.argv[3])
g['allocation_sha256']=meter.digest('independent')
g['resources']=[0,1]
x=meter.Meter(sys.argv[2],grant=g,grant_sha256=meter.digest(g))
try:
    x.begin('cpu_test',{})
except FileExistsError:
    sys.exit(15)
x.finish(meter.digest(time.perf_counter_ns()))
"""

        def run():
            import json

            return subprocess.run(
                [sys.executable, "-B", "-c", code, SCRIPTS, str(self.root), json.dumps(self.grant)],
                timeout=20,
                check=False,
            ).returncode

        m.begin("cpu_test", {})
        self.assertEqual(run(), 15)
        m.finish(digest(time.perf_counter_ns()))
        self.assertEqual(run(), 0)
        self.assertEqual(self.open().report(), m.report())
        self.assertGreater(m.report()["settled_card_ns"], 0)

    def test_approval_expiry_and_crash_quarantine(self):
        req = dict(action="baseline", review_sha256=self.grant["review_sha256"])
        bad = self.open(approve=lambda req: True)
        bad.allocation_for({})
        with self.assertRaisesRegex(ValueError, "unapproved"):
            bad.authorize(req)
        with self.assertRaisesRegex(ValueError, "expired"):
            self.open(_grant(expires_unix_ns=1)).guard()
        m = self.open()
        m.begin("cpu_test", {})
        m.abort()
        with self.assertRaisesRegex(ValueError, "interrupted lease"):
            self.open()
        with self.assertRaises(FileExistsError):
            self.open(_grant(allocation_sha256=digest("other"))).begin("cpu_test", {})

    def test_missing_release_and_changed_original(self):
        m = self.open()
        m.begin("cpu_test", {})
        with self.assertRaisesRegex(ValueError, "release"):
            m.finish("none")
        m.finish(digest(time.perf_counter_ns()))
        path = next(m.folder.glob("*.json"))
        path.write_bytes(path.read_bytes().replace(b"cpu_test", b"cpu_fake"))
        with self.assertRaisesRegex(ValueError, "changed allocation"):
            self.open()

    def test_dead_process_and_expired_current_lease_do_not_reset_the_clock(self):
        import json

        code = """
import sys, json, os
sys.path.insert(0,sys.argv[1])
import switch_ascend_lease as meter
g=json.loads(sys.argv[3])
m=meter.Meter(sys.argv[2],grant=g,grant_sha256=meter.digest(g))
m.begin('cpu_test',{})
os._exit(16)
"""
        child = subprocess.run(
            [sys.executable, "-B", "-c", code, SCRIPTS, str(self.root), json.dumps(self.grant)],
            timeout=20,
            check=False,
        )
        self.assertEqual(child.returncode, 16)
        with self.assertRaisesRegex(ValueError, "unsettled"):
            self.open().assert_released()
        grant = _grant(resources=[1], allocation_sha256=digest("separate"), limit_ns=100_000_000)
        m = self.open(grant)
        m.begin("cpu_test", {})
        time.sleep(0.11)
        with self.assertRaisesRegex(ValueError, "exhausted"):
            m.guard()
        m.finish(digest(time.perf_counter_ns()))
        self.assertGreater(m.report()["overrun_card_ns"], 0)
        with self.assertRaisesRegex(ValueError, "over-budget"):
            m.assert_released()
        with self.assertRaisesRegex(ValueError, "exhausted"):
            self.open(grant).begin("cpu_test", {})

    def _register(self, *, serving=False, plan=None):
        meter = self.open()
        allocation, _ = meter.allocation_for({})
        review = self.grant["review_sha256"]
        req = dict(step=0, screen_prefix_sha256=digest(allocation))
        meter.authorize(
            dict(action="screen_and_reprofile", request_sha256=digest(req), review_sha256=review)
        )

        @contextmanager
        def screen(name, config, sid):
            proof = dict(
                sample_id=sid,
                rank_proofs={str(i): digest([sid, i]) for i in range(meter._count)},
            )
            yield proof
            proof["released"] = True

        with meter.screen(screen, "control", {}, digest("screen")) as proof:
            time.sleep(0.001)
        stream = dict(request_sha256=digest(req), cells=[dict(pairs=[[proof]])])
        meter.settle_screen(req, stream)
        spec = dict(hardware_sha256=self.grant["hardware_sha256"], devices=1)
        plan = plan or dict(scope="fixture", arms=dict(new_native=spec), warmups=0)
        bill = dict(eligible_for_review=True, outstanding_ns=1)
        if serving:
            plan.update(
                repeats=1, arms=dict.fromkeys(("old_best", "new_native", "new_optimized"), spec)
            )
            settings = dict(aliases={}, session_s=3, cleanup_s=1, timeout_s=2)
            plan["preflight"] = dict(profiles=dict(new=dict(concurrent_validation=settings)))
        bill.update(billing.concurrent.commitment(plan))
        bill["outstanding_ns"] += bill.get("concurrent_reserve_ns", 0)
        payload = dict(plan=plan, decision={}, price={}, limit_ns=self.grant["limit_ns"])
        common = dict(plan_sha256=digest(plan), decision_sha256=digest({}), review_sha256=review)
        meter.authorize(dict(common, action="open_register", limit_ns=payload["limit_ns"]))
        # A one-slot CPU test cannot pass the full workload gate. Only shorten admission.
        with patch.object(billing.budget, "account", return_value=bill):
            initial = meter.register(payload)
        return meter, initial, common, plan

    def test_concurrent_hold_survives_restart_and_cannot_be_overridden_by_quality_request(self):
        with patch("switch_rewrite_concurrent.review", return_value=dict(session_s=3)):
            meter, initial, common, _ = self._register(serving=True)
        meter.state["sections"] = [{}] * 4
        meter._save()
        request = dict(
            common,
            action="quality",
            contract_sha256=digest("business"),
            task_sha256=initial["task_sha256"],
            service_evidence=True,
        )
        with self.assertRaisesRegex(ValueError, "need_concurrent"):
            self.open(approve=self.fail).authorize(request)

    def _paid_sections(self, meter, initial):
        manifest = initial["task_manifest"]
        for i in range(4):
            meter.begin("benchmark", dict(section=i))
            lease = meter.finish(digest(i))
            manifest = dict(
                manifest,
                leases=[*manifest["leases"], billing._slot(lease, "benchmark")],
                ledger_sha256=digest(lease),
            )
            result = dict(task_manifest=manifest, task_sha256=digest(manifest))
            meter.state["sections"].append(dict(result=result))
            meter._save()
        return manifest

    def test_child_charge_is_cumulative_and_persisted_after_failure(self):
        import switch_concurrent_budget_cases as data

        cls = data.ConcurrentBudget
        cls.setUpClass()
        plan = cls.entry["plan"]
        self.grant.update(
            hardware_sha256=plan["arms"]["new_native"]["hardware_sha256"],
            resources=[3, 1, 2, 0],
        )
        parent, initial, common, _ = self._register(plan=plan)
        manifest = self._paid_sections(parent, initial)
        before = parent.report()["settled_card_ns"]
        grant = dict(
            self.grant,
            allocation_sha256=billing.link.allocation(plan, manifest),
            review_sha256=digest(cls.approval),
            limit_ns=cls.service,
        )
        proof = dict(root=str(self.root), grant=grant, grant_sha256=digest(grant))
        child = billing.Meter(self.root, grant=grant, grant_sha256=digest(grant))

        def capture(fault=None):
            report = data.online.host.run(
                plan,
                cls.approval,
                child,
                factory=lambda *args: data.online.Service(plan, *args, fault=fault),
                approve=lambda *args: True,
            )
            return dict(proof, head_sha256=report["head_sha256"])

        for wrong in (
            dict(grant, resources=sorted(grant["resources"])),
            dict(grant, expires_unix_ns=grant["expires_unix_ns"] + 1),
            dict(grant, limit_ns=grant["limit_ns"] + 1),
        ):
            with self.assertRaises(ValueError):
                parent.check_concurrent(plan, wrong, digest(wrong))
        self.assertEqual(
            parent.check_concurrent(plan, grant, digest(grant)), (manifest, cls.approval)
        )
        first = capture()
        with self.assertRaises(ValueError):
            parent.reconcile_concurrent(plan, dict(first, root=str(self.root.parent)), write=True)
        preview = parent.reconcile_concurrent(plan, first, write=False)
        self.assertEqual(parent.report()["settled_card_ns"], before)
        self.assertEqual(preview["status"], "pending")
        self.assertEqual(parent.reconcile_concurrent(plan, first, write=True), preview)
        self.assertEqual(
            self.open().report()["settled_card_ns"], before + preview["settled_card_ns"]
        )
        second = capture("timeout")
        failed = parent.reconcile_concurrent(plan, second, write=True)
        self.assertEqual((failed["status"], failed["sessions"]), ("failed", 2))
        head = parent.head
        restarted = self.open()
        self.assertEqual(restarted.reconcile_concurrent(plan, second, write=True), failed)
        self.assertEqual(restarted.head, head)
        self.assertEqual(
            restarted.report()["settled_card_ns"], before + child.report()["settled_card_ns"]
        )
        with self.assertRaises(ValueError):
            restarted.reconcile_concurrent(plan, first, write=True)
        with self.assertRaisesRegex(ValueError, "need_concurrent"):
            restarted.authorize(
                dict(
                    common,
                    action="quality",
                    task_sha256=initial["task_sha256"],
                    contract_sha256=digest("quality"),
                    concurrent_sha256=digest(failed),
                )
            )

    def test_quality_requires_durable_payment_and_fresh_verified_summary(self):
        # Exercise admission with a stub verifier. CPU observations never return a pass.
        with patch.object(billing.concurrent, "review", return_value=dict(session_s=3)):
            parent, initial, common, plan = self._register(serving=True)
        manifest = self._paid_sections(parent, initial)
        hold = parent.state["concurrent_commitment"]
        grant = dict(
            self.grant,
            allocation_sha256=digest("separate"),
            review_sha256=hold["concurrent_review_sha256"],
            limit_ns=hold["concurrent_reserve_ns"],
        )
        proof = dict(
            root=str(self.root), grant=grant, grant_sha256=digest(grant), head_sha256=digest("last")
        )
        summary = dict(
            status="passed",
            end_ns=time.perf_counter_ns(),
            task_sha256=digest(manifest),
            review_sha256=grant["review_sha256"],
            grant_sha256=digest(grant),
            head_sha256=proof["head_sha256"],
            report_sha256=digest("report"),
            settled_card_ns=100,
            sessions=16,
            required_sessions=16,
            failure=None,
            comparisons=[],
        )
        request = dict(
            common,
            action="quality",
            contract_sha256=digest("quality"),
            task_sha256=initial["task_sha256"],
            concurrent_sha256=digest(summary),
        )
        with patch.object(billing.link, "verify", return_value=summary):
            parent.reconcile_concurrent(plan, proof, write=False)
            with self.assertRaisesRegex(ValueError, "need_concurrent"):
                parent.authorize(request)
            parent.reconcile_concurrent(plan, proof, write=True)
            with self.assertRaisesRegex(ValueError, "need_concurrent"):
                parent.authorize(dict(request, concurrent_sha256=digest("other")))
            self.assertEqual(parent.authorize(request), digest(request))
            fresh = self.open()
            with self.assertRaisesRegex(ValueError, "need_concurrent"):
                fresh.authorize(request)
            fresh.reconcile_concurrent(plan, proof, write=False)
            self.assertEqual(fresh.authorize(request), digest(request))
            fresh.require_concurrent(plan, summary)
            with self.assertRaisesRegex(ValueError, "need_concurrent"):
                fresh.require_concurrent(plan, dict(summary, sessions=1))
            with self.assertRaisesRegex(ValueError, "need_concurrent"):
                fresh.require_concurrent(dict(plan, changed=True), summary)

    def test_subprocess_activation_actual_clock_native_usage_and_idempotent_close(self):
        meter, initial, common, plan = self._register()
        task = initial["task_sha256"]
        meter.authorize(dict(common, section=["front", "batches"], task_sha256=task))
        sid = digest("sample")

        class Worker:
            def launch(self):
                self.proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-B",
                        "-c",
                        "import sys;print('ready',flush=True);sys.stdin.buffer.read(1)",
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                )

            def state(self):
                require_ready = self.proc.stdout.readline().strip()
                if require_ready != b"ready":
                    raise ValueError("missing standalone CPU worker")
                return dict(sample_sha256=sid, activation_sha256=digest([sid, self.proc.pid]))

            def release(self):
                self.proc.communicate(b"x", timeout=10)
                return dict(sample_sha256=sid, released=self.proc.returncode == 0, quiescent=True)

        owner = meter.session(Worker(), "new_native", sid)
        owner.launch()
        try:
            start = owner.state()
            begin = time.perf_counter_ns()
            time.sleep(0.002)
            end = time.perf_counter_ns()
        finally:
            exit_row = owner.release()
        release = dict(
            exit_row,
            activation_sha256=start["activation_sha256"],
            ranks=[dict(released=True, release_sha256=digest([start, exit_row]))],
        )
        event = dict(
            schema="switch-rewrite-engine/v1",
            completed=True,
            start=start,
            end=release,
            task_sha256=task,
        )
        meter.observe(event)
        arm = dict(
            start, name="new_native", groups=[dict(start_ns=begin, requests=[dict(end_ns=end)])]
        )
        receipt = dict(
            section="batches", control="new_native", batches=[dict(batch=1, rounds=[[arm]])]
        )
        request = dict(
            section=["front", "batches"],
            plan_sha256=digest(plan),
            receipt=receipt,
            activations=[event],
            previous=initial,
            receipts_sha256=[digest(receipt)],
            idempotency_key=digest([task, digest(receipt)]),
        )
        with self.assertRaisesRegex(ValueError, "changed benchmark"):
            meter.settle(dict(request, activations=[]))
        closed = meter.settle(request)
        real = billing.usage._account(plan, [receipt], [digest(receipt)], closed["ledger"], set())
        self.assertEqual(real["card_ns"], meter.report()["by_purpose_card_ns"]["benchmark"])
        self.assertEqual(real["parts_card_ns"]["measured"], end - begin)
        self.assertEqual(self.open().settle(request), closed)
        with self.assertRaisesRegex(ValueError, "matching released"):
            self.open().settle(dict(request, receipt={}))
