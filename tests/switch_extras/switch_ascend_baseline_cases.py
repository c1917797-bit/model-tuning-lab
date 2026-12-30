"""Local lease accounting only. No driver, model, or device."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import switch_ascend_settlement_cases as fx

digest, billing = fx.digest, fx.billing


class InterruptedBaseline(unittest.TestCase):
    def test_pinned_repair_never_relaunches_or_rebills_and_requires_originals(self):
        helper = fx.fx.EngineCycle
        helper.setUpClass()
        self.addCleanup(helper.doClassCleanups)
        host = helper()
        host.setUp()
        self.addCleanup(host.doCleanups)
        cycle = fx.fx.cycle
        grant = fx._grant(
            resources=list(range(4)),
            hardware_sha256=host.inputs["review"]["hardware_sha256"],
            review_sha256=host.inputs["review_sha256"],
        )
        kwargs = dict(grant=grant, grant_sha256=digest(grant))
        meter = billing.Settlement(host.root, **kwargs, approve=host.authorize)
        allocation = meter.allocation_for(cycle.dispatch.prepare(**host.inputs)["reserves"])
        audit = host.root / "audit"
        audit.mkdir(mode=0o700)

        def archive(event):
            cycle._record(audit / (digest(event) + ".json"), event)
            return meter.observe(event)

        host.authorize, host.audit = meter.authorize, archive
        launch = host.open_profile
        host.open_profile = lambda sid, cfg: meter.profile(launch(sid, cfg), sid)
        original = cycle.fixed._Log.put

        def stop(log, kind, value):
            if kind == "baseline":
                raise RuntimeError("after release")
            return original(log, kind, value)

        with (
            patch.object(cycle.fixed._Log, "put", stop),
            self.assertRaisesRegex(RuntimeError, "after release"),
        ):
            host.invoke(diagnostic_only=True, allocation=allocation)
        bill = meter.assert_released()
        self.assertEqual(bill["settlements"], 1)
        meter = billing.Settlement(host.root, **kwargs, approve=self.fail, allocation=allocation)
        meter.audit_root = audit
        host.after_baseline = meter.after_baseline
        host.recover_baseline = meter.recover_baseline
        host.authorize = host.open_profile = host.activate = host.stream = self.fail
        study = host.root / "studies" / "trial"
        log = study / "screen"
        head = json.loads((log / "00000001.json").read_bytes())["sha256"]

        def invoke(pin=head, trials=1, **options):
            return host.invoke(
                allocation=allocation,
                max_trials=trials,
                expected_sha256=pin,
                diagnostic_only=True,
                **options,
            )

        for result in (invoke(None), invoke(trials=0)):
            self.assertEqual((result["action"], result["screen_sha256"]), ("interrupted", head))
        with self.assertRaisesRegex(ValueError, "different cycle head"):
            invoke(digest("different"))
        with self.assertRaises(ValueError):
            invoke(timeout_s=17)
        capture = study / "baseline"
        for path in (
            next(audit.glob("*.json")),
            capture / "receipt.json",
            next((capture / "raw").rglob("*.csv")),
        ):
            original_bytes = path.read_bytes()
            path.write_bytes(original_bytes + b"\n")
            with self.assertRaises(ValueError):
                invoke()
            path.write_bytes(original_bytes)
            self.assertFalse((log / "00000002.json").exists())
        fixed = invoke()
        self.assertEqual(fixed["action"], "baseline_recovered")
        self.assertNotEqual(fixed["screen_sha256"], head)
        self.assertEqual(json.loads((log / "00000002.json").read_bytes())["kind"], "baseline")
        replay = invoke(fixed["screen_sha256"], trials=0)
        self.assertEqual(replay["screen_sha256"], fixed["screen_sha256"])
        self.assertEqual(replay["post_baseline_limit_ns"], meter._source["header"]["limit_ns"])
        self.assertEqual(meter.report(), bill)
        self.assertEqual(host.grants, ["baseline"])


class Baseline(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.grant = fx._grant(resources=[0, 1])
        self.auth = dict(
            action="baseline",
            review_sha256=self.grant["review_sha256"],
            runtime_sha256=digest("engine"),
        )

    def open(self, allocation=None):
        return billing.Settlement(
            self.root,
            grant=self.grant,
            grant_sha256=digest(self.grant),
            approve=digest,
            allocation=allocation,
        )

    def close(self, cap):
        meter = self.open()
        price = dict(remaining_card_ns=cap, card_seconds=cap / 10**9)
        pre = dict(profiles=dict(new=dict(price=price)))
        self.book = dict(entries=[dict(plan=dict(preflight=pre))])
        allocation = meter.allocation_for(self.book)
        meter.authorize(self.auth)
        sid = "initial"
        ranks = [dict(activation_sha256=digest(i)) for i in range(2)]
        exits = [
            dict(rank, run_id=sid, released=True, release_sha256=digest(["exit", i]))
            for i, rank in enumerate([*ranks, {}])
        ]
        session = meter.profile(
            SimpleNamespace(launch=lambda: None, state=lambda: {}, release=lambda: exits[-1]), sid
        )
        session.launch()
        session.state()
        session.release()
        profile = digest("baseline profile")
        meter.observe(
            dict(run_id=sid, activations=ranks, releases=exits, after_profile_sha256=profile)
        )
        observed = dict(
            status="collected",
            schema="switch-reprofile/v1",
            plan=dict(run_id=sid, identity_sha256=self.auth["runtime_sha256"], expected_ranks=2),
            profile=dict(evidence_sha256=profile),
        )
        observed["receipt_sha256"] = digest(observed)
        return meter, allocation, observed

    def test_paid_baseline_limits_both_draws_and_restarts_from_original_empty_head(self):
        cap = 10**14 + 17
        meter, original, observed = self.close(cap)
        report = meter.assert_released()
        charge = report["by_purpose_card_ns"]["baseline"]
        source, pin = meter.after_baseline(original, observed)
        self.assertEqual(source["header"]["limit_ns"], cap - charge)
        self.assertEqual(original[0]["header"]["limit_ns"], self.grant["limit_ns"])
        self.assertEqual(pin, digest(source))
        self.assertEqual(source, meter._source)
        self.assertEqual(meter.allocation_for(self.book), original)
        restarted = self.open(original)
        self.assertEqual(restarted.allocation_for(self.book), original)
        self.assertEqual(restarted.after_baseline(original, observed), (source, pin))
        self.assertEqual(restarted.assert_released(), report)
        with self.assertRaisesRegex(ValueError, "baseline"):
            restarted.authorize(self.auth)
        with self.assertRaises(ValueError):
            restarted.after_baseline((source, pin), observed)
        for field in ("run_id", "identity_sha256", "expected_ranks", "evidence_sha256"):
            edited = deepcopy(observed)
            edited["profile" if field == "evidence_sha256" else "plan"][field] = digest("other")
            del edited["receipt_sha256"]
            edited["receipt_sha256"] = digest(edited)
            with self.subTest(field=field), self.assertRaises(ValueError):
                restarted.after_baseline(original, edited)
        self.assertEqual(restarted.report(), report)

    def test_grant_ceiling_takes_precedence_over_larger_price(self):
        meter, original, observed = self.close(self.grant["limit_ns"] * 2)
        source, _ = meter.after_baseline(original, observed)
        self.assertEqual(
            source["header"]["limit_ns"], self.grant["limit_ns"] - meter.report()["settled_card_ns"]
        )

    def test_screen_sublimit_exhausted_during_baseline_stops_new_screen(self):
        meter, original, observed = self.close(1)
        source, _ = meter.after_baseline(original, observed)
        self.assertEqual(source["header"]["limit_ns"], 0)
        with self.assertRaises(ValueError):
            meter.authorize(dict(self.auth, action="screen_and_reprofile"))
