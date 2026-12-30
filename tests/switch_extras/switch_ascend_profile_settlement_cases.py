"""Local reprofile settlement counterexamples. No device or external data."""

from copy import deepcopy
import json
import subprocess
import sys
import unittest
from unittest.mock import patch

import switch_ascend_settlement_cases as fx
import switch_profile_cycle_cases as replicas

digest = fx.digest


class CompletedProfile(unittest.TestCase):
    def fixture(self):
        trial = fx.FailedReprofile()
        self.addCleanup(trial.doCleanups)
        trial.setUp()
        return trial

    def test_paid_failed_exit_cannot_be_submitted_as_success(self):
        for overlap in (True, False):
            trial = self.fixture()
            m = trial.meter
            folder, _ = trial.capture(m, "first", failed=True, overlap=overlap)
            before = m.report()
            invented = dict(
                trial.stream, reprofile_phase="decode", after_profile_sha256=digest("after")
            )
            with self.subTest(overlap=overlap), self.assertRaisesRegex(ValueError, "completed"):
                m.settle_reprofile(trial.req, invented)
            self.assertEqual(m.report(), before)
            self.assertNotIn("reprofile", m._source["leases"][-1])
            m.failed_reprofile(folder, trial.req, trial.source, trial.auth)
            self.assertTrue(fx.billing.recovery.waiting(m._source["leases"][-1]))
            self.assertEqual(m.report()["settled_card_ns"], before["settled_card_ns"])

    def test_restarted_retry_must_rebuild_the_exact_paid_screen_before_approval(self):
        trial = self.fixture()
        auth = trial.retry(trial.meter)
        m = trial.open(allocation=trial.allocation)
        before = m.report()
        for changed in (
            dict(trial.stream, cells=[]),
            fx.billing.recovery.raw(trial.stream),
            dict(trial.stream, reprofile_failures_sha256=digest("other review")),
        ):
            with patch.object(m, "approve", side_effect=self.fail):
                with self.assertRaisesRegex(ValueError, "reviewed screening"):
                    m.authorize(dict(auth, receipt_sha256=digest(changed)))
            self.assertEqual(m.report(), before)
        self.assertEqual(m.authorize(auth), digest(auth))

    def collected(self, trial, layout):
        m, run = trial.meter, trial.auth["run_id"]
        path = trial.root / "success"
        if layout:
            owner = replicas.Session(m, run, trial.cfg, 0)
            owner.members = owner.members[:2]
            owner.prompts = [dict(tokens=n, sha256=digest(n)) for n in (5, 2)]
        else:
            owner = fx.profiles.Session(run, trial.cfg)

        def audit(event):
            raw = json.loads((path / "receipt.json").read_bytes())
            self.assertTrue(owner.closed and all(w.closed for w in owner.members))
            self.assertEqual(event["after_profile_sha256"], raw["profile"]["evidence_sha256"])
            self.assertNotIn("overlap_failure_sha256", event)
            return m.observe(event)

        hooks = fx.profiles.cycle.bind(
            lambda name, _: m.profile(owner, name),
            run_id=run,
            identity_sha256=fx.profiles.IDENTITY,
            expected_ranks=2,
            journal=audit,
        )
        with hooks["profile_activation"](trial.cfg):
            raw = fx.profiles.rp.collect(
                path,
                run_id=run,
                expected_ranks=2,
                identity_sha256=fx.profiles.IDENTITY,
                treatment_sha256=digest(trial.cfg),
                step=hooks["profile_step"],
                capture=hooks["profile_capture"],
            )
            self.assertEqual(raw["status"], "collected", raw)
            self.assertIsNone(m.profile_event)
        profile = raw["profile"]
        receipt = dict(
            trial.stream, reprofile_phase="decode", after_profile_sha256=profile["evidence_sha256"]
        )
        if layout:
            receipt["synchronization"] = profile["synchronization"]
        return receipt

    def test_only_the_collected_evidence_can_close_an_ordinary_trial(self):
        trial = self.fixture()
        receipt = self.collected(trial, False)
        m = trial.meter
        before = m.report()
        saved = deepcopy(m.profile_event)
        stale = dict(receipt, after_profile_sha256=digest("another profile"))
        with self.assertRaises(ValueError):
            m.settle_reprofile(trial.req, stale)
        m.profile_event.update(after_profile_sha256=stale["after_profile_sha256"])
        with self.assertRaises(ValueError):
            m.settle_reprofile(trial.req, stale)
        self.assertEqual(m.report(), before)
        m.profile_event = saved
        source, _ = m.settle_reprofile(trial.req, receipt)
        self.assertEqual(
            source["leases"][-1]["reprofile"]["after_profile_sha256"],
            receipt["after_profile_sha256"],
        )
        self.assertEqual(m.report()["settled_card_ns"], before["settled_card_ns"])

    def test_incomplete_worker_archive_or_mismatched_clock_cannot_pass(self):
        for edit in (
            lambda event: event["exports"].pop(),
            lambda event: event["exports"][0].update(closed=False),
            lambda event: event["activations"][0].update(clock_sha256=digest("another clock")),
            lambda event: event["layout"]["ranks"][0].update(physical=9),
        ):
            trial = self.fixture()
            m = trial.meter
            observe = m.observe

            def altered(event):
                edit(event)
                return observe(event)

            with patch.object(m, "observe", altered):
                receipt = self.collected(trial, True)
            before = m.report()
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                m.settle_reprofile(trial.req, receipt)
            self.assertEqual(m.report(), before)

    def test_reviewed_replica_capture_cannot_drop_layout_or_prior_failure(self):
        trial = self.fixture()
        m = trial.meter
        trial.auth = trial.retry(m, overlap=True)
        m.authorize(trial.auth)
        receipt = self.collected(trial, True)
        before = m.report()
        for key in ("synchronization", "reprofile_failures_sha256"):
            changed = dict(receipt)
            changed.pop(key)
            with self.subTest(key=key), self.assertRaises(ValueError):
                m.settle_reprofile(trial.req, changed)
        with self.assertRaises(ValueError):
            m.settle_reprofile(trial.req, dict(receipt, cells=[]))
        self.assertEqual(m.report(), before)
        source, _ = m.settle_reprofile(trial.req, receipt)
        self.assertEqual(len(source["leases"][-1]["reprofile_failures"]), 1)
        self.assertEqual(m.report()["settled_card_ns"], before["settled_card_ns"])

    def paired(self, retry, registered):
        trial = self.fixture()
        meter = trial.meter
        if retry:
            trial.auth = trial.retry(meter, overlap=True)
            meter.authorize(trial.auth)
        receipt = self.collected(trial, retry)
        path = trial.root / "paired.json"
        path.write_text(json.dumps(receipt), encoding="utf-8")
        if registered:
            meter.settle_reprofile(trial.req, receipt)
        prefix = trial.source if retry else trial.allocation[0]
        args = trial.req, json.loads(path.read_bytes()), prefix, trial.auth["previous_sha256"]
        return trial, args

    def test_preview_and_idempotent_registration_before_or_after_cycle_log_gap(self):
        for retry in (False, True):
            for registered in (False, True):
                trial, args = self.paired(retry, registered)
                restored = trial.open(allocation=trial.allocation)
                before = restored.report()
                with patch.object(restored, "approve", side_effect=self.fail):
                    view = restored.recover_paired_reprofile(*args)
                    self.assertEqual(restored.report(), before)
                    self.assertEqual(view["authorization"], trial.auth)
                    self.assertEqual(view["screen"], None if retry else trial.source["leases"][-1])
                    result = restored.recover_paired_reprofile(*args, commit=True)
                self.assertEqual(result, view)
                source, pin = result["closed"]
                self.assertEqual(pin, digest(source))
                self.assertEqual(source, restored._source)
                after = restored.report()
                self.assertEqual(after["head_sha256"] == before["head_sha256"], registered)
                self.assertEqual(after["settlements"], 3 if retry else 2)
                self.assertEqual(after["settled_card_ns"], before["settled_card_ns"])
                again = trial.open(allocation=trial.allocation)
                self.assertEqual(again.recover_paired_reprofile(*args, commit=True), result)
                self.assertEqual(again.report(), after)

    def test_fresh_process_reopens_only_the_original_grant_and_release(self):
        trial, args = self.paired(True, False)
        payload = trial.root / "resume.json"
        payload.write_text(json.dumps([trial.grant, trial.allocation, args]), encoding="utf-8")
        before = trial.meter.report()
        program = """
import json, sys
from pathlib import Path
from switch_ascend_settlement import Settlement, digest
p = Path(sys.argv[1])
grant, allocation, args = json.loads(p.read_bytes())
m = Settlement(p.parent, grant=grant, grant_sha256=digest(grant), approve=digest, allocation=allocation)
assert m.pid != m.state['closed'][-1]['owner']['pid']
print(m.recover_paired_reprofile(*args, commit=True)['closed'][1])
"""
        child = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-c", program, str(payload)],
            cwd=fx.SCRIPTS,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        restored = trial.open(allocation=trial.allocation)
        self.assertEqual(child.stdout.strip(), digest(restored._source))
        self.assertEqual(restored.report()["settled_card_ns"], before["settled_card_ns"])
        restored.grant["review_sha256"] = digest("foreign")
        with self.assertRaises(ValueError):
            restored.recover_paired_reprofile(*args)

    def test_missing_audit_conflict_and_changed_inputs_never_publish_a_child(self):
        trial, args = self.paired(True, False)
        restored = trial.open(allocation=trial.allocation)
        req, receipt, prefix, previous = args
        before = restored.report()
        for bad in (
            (req, receipt, prefix, digest("another screen head")),
            (req, receipt, trial.allocation[0], previous),
            (req, dict(receipt, after_profile_sha256=digest("other")), prefix, previous),
            (req, dict(receipt, reprofile_phase="prefill"), prefix, previous),
            (dict(req, step=1), receipt, prefix, previous),
        ):
            with self.assertRaises(ValueError):
                restored.recover_paired_reprofile(*bad, commit=True)
        with patch.object(restored, "pending", object()), self.assertRaises(ValueError):
            restored.recover_paired_reprofile(*args, commit=True)
        audit = trial.root / "audit"
        audit.mkdir(mode=0o700)
        restored.audit_root = audit
        with self.assertRaisesRegex(ValueError, "missing original"):
            restored.recover_paired_reprofile(*args, commit=True)
        event = trial.meter.profile_event
        path = audit / (digest(event) + ".json")
        path.write_text(json.dumps(dict(event, exports=[]), sort_keys=True))
        with self.assertRaisesRegex(ValueError, "changed original"):
            restored.recover_paired_reprofile(*args, commit=True)
        self.assertEqual(restored.report(), before)
        path.write_text(json.dumps(event, sort_keys=True))
        restored.recover_paired_reprofile(*args, commit=True)
        changed = dict(receipt, after_attribution_sha256=digest("added later"))
        with self.assertRaisesRegex(ValueError, "different paired"):
            restored.recover_paired_reprofile(req, changed, prefix, previous, commit=True)
