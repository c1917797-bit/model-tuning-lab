"""Interrupt, settle, approve, and resume a synthetic post-screen capture."""

from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import unittest
from unittest.mock import Mock

import switch_screen_reprofile_cases as fixture
import switch_rewrite_task_cases as suite

joint, digest = fixture.joint, fixture.digest
r = joint.recovery
NS = 10**9


@contextmanager
def abort(raw, run, count):
    yield
    raise RuntimeError("private data")


class Recovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = fixture.FundedTrial
        base.setUpClass()
        cls.addClassCleanup(base.doClassCleanups)

    def setUp(self):
        unit = self.u = fixture.FundedTrial()
        unit.setUp()
        self.addCleanup(unit.doCleanups)
        self.f = f = unit.f
        f.policy.update(screen_cost_quantile_bp=8000, screen_cost_regime=True)
        old = unit.capture
        unit.capture = abort
        settle = Mock()
        with self.assertRaisesRegex(ValueError, "incomplete reprofile"):
            unit.trial("broken", settle)
        settle.assert_not_called()
        unit.capture = old
        self.root = f.root / "broken"
        self.src = unit.closed
        self.close = self.bill(self.root, self.src)

    def bill(self, folder, source):
        parent = source["leases"][-1]
        event = joint.load(folder / "reprofile-incident.json")
        start = r.cursor(parent) + 1
        return dict(
            incident_sha256=event["incident_sha256"],
            prior_sha256=digest(source),
            lease_sha256=digest(["extra", start]),
            release_sha256=digest(["released", start]),
            hardware_sha256=parent["hardware_sha256"],
            clock_sha256=parent["clock_sha256"],
            start_ns=start,
            end_ns=start + 2 * NS,
            devices=4,
        )

    def args(self, source):
        return dict(
            self.u.unit.inputs(), screen_allocation=source, screen_allocation_sha256=digest(source)
        )

    def replay(self, source, stream, **kwargs):
        f = self.f
        return joint.rank.plan(
            f.case, f.space, f.profile, f.policy, [stream], **self.args(source), **kwargs
        )

    def recover(self, folder=None, source=None, closed=None, *, allow=True):
        folder = folder or self.root
        source = source or self.src
        closed = closed or self.close
        args = folder, source, digest(source), closed, digest(closed)
        pending, receipt, pin = r.recover(*args)
        if allow is None:
            return pending, receipt
        review = dict(
            reviewed_ns=closed["end_ns"] + 10,
            review_sha256=digest(["clear", pin]),
            allow_retry=allow,
            attempt_sha256=pin,
        )
        source, receipt, _ = r.recover(*args, review)
        return source, receipt

    def retry(self, source, stream, name="retry", run="retry", capture=None):
        def settle(req, record):
            parent = source["leases"][0]
            child = fixture.child(parent, record)
            child["start_ns"] = r.cursor(parent)
            child["end_ns"] = child["start_ns"] + NS
            self.settled = dict(source, leases=[dict(parent, reprofile=child)])
            return self.settled, digest(self.settled)

        unused = Mock(side_effect=AssertionError("second screen"))
        f = self.f
        result = joint.trial(
            f.case,
            f.policy,
            f.profile,
            self.u.before,
            f.root / name,
            history=[stream],
            references=f.ref,
            activate=unused,
            stream=unused,
            profile_step=self.u.step,
            profile_activation=self.u.activation,
            profile_capture=capture or self.u.capture,
            run_id=run,
            resume_reprofile=True,
            settle_reprofile=settle,
            attempt_dir=f.root,
            **self.args(source),
        )
        unused.assert_not_called()
        return result

    def test_interrupted_stream_cannot_publish_or_resume_until_released_and_reviewed(self):
        self.assertFalse((self.root / "paired.json").exists())
        self.assertFalse((self.root / "decision.json").exists())
        event = joint.load(self.root / "reprofile-incident.json")
        self.assertEqual(event["collector"]["stage"], "export")
        self.assertNotIn("private data", json.dumps(event))
        with self.assertRaisesRegex(ValueError, "unsettled"):
            self.replay(self.src, joint.load(self.root / "stream.json"))
        source, stream = self.recover(allow=None)
        result = self.replay(source, stream)
        step = result["decision"]
        self.assertEqual(step["action"], "reprofile_review")
        self.assertNotIn("request", step)
        self.assertEqual(
            step["screen_budget"]["settlement"]["charged_ns"], [self.u.actual + 8 * NS]
        )
        with self.assertRaisesRegex(ValueError, "reviewed retry"):
            self.retry(source, stream)
        source, stream = self.recover(allow=False)
        self.assertEqual(self.replay(source, stream)["decision"]["action"], "screening_pass")
        with self.assertRaisesRegex(ValueError, "reviewed retry"):
            self.retry(source, stream)
        self.assertEqual(self.u.events, ["screen settled", "activated", "released"])

    def test_retry_uses_only_capture_and_final_ledger_counts_each_lease_once(self):
        source, stream = self.recover()
        with self.assertRaisesRegex(ValueError, "fresh run"):
            self.retry(source, stream, run="after")
        result = self.retry(source, stream)
        self.assertEqual(self.u.events.count("screen settled"), 1)
        self.assertEqual(self.u.events.count("released"), 2)
        with self.assertRaises(FileExistsError):
            self.retry(source, stream, name="again", run="different")
        paired = joint.load(self.f.root / "retry" / "paired.json")
        audit = {}
        saved = self.replay(self.settled, paired, _cost_audit=audit)
        self.assertEqual(saved["decision"], result["decision"])
        self.assertEqual(saved["decision"]["action"], "screening_pass")
        self.assertTrue(audit["regime_enabled"])
        self.assertEqual(audit["failure_ns"], 8 * NS)
        self.assertEqual(audit["total_paid_ns"], self.u.actual + 12 * NS)
        self.assertEqual(audit["rows"][0]["paid_ns"], self.u.actual + 4 * NS)
        self.assertEqual(len(saved["observations"]), 1)
        self.handoff(saved, self.settled, self.u.actual + 12 * NS)

    def handoff(self, saved, source, charge):
        header = source["header"]
        winner = saved["decision"]["rewrite_validation"]["plan_sha256"]
        checked = next(e for e in self.u.unit.book["entries"] if digest(e["plan"]) == winner)
        ledger = dict(
            schema="switch-screen-leases/v1",
            clock_sha256=header["clock_sha256"],
            plan_sha256=winner,
            decision_sha256=digest(saved),
            leases=source["leases"],
        )
        args = dict(
            **checked, decision=saved, screen_ledger=ledger, limit_ns=header["limit_ns"] - charge
        )
        manifest = suite.register(args, header["limit_ns"])
        for key in ("allocation_sha256", "clock_sha256"):
            manifest[key] = header[key]
        parent = ledger["leases"][0]
        fields = manifest["leases"][0].keys() - {"purpose"}
        additional = parent[r.FAILURES] + ([parent["reprofile"]] if "reprofile" in parent else [])
        for extra in additional:
            manifest["leases"].append(dict(purpose="screen", **{k: extra[k] for k in fields}))
        bill = suite.run(args, manifest)
        self.assertEqual(bill["task"]["lease_count"], len(additional) + 1)
        self.assertEqual(bill["task"]["actual_ns"], charge)
        self.assertEqual(bill["task"]["additional_screen_ns"], 0)
        self.assertEqual(bill["task"]["available_for_benchmark_ns"], args["limit_ns"])
        del manifest["leases"][1]
        with self.assertRaisesRegex(ValueError, "omitted"):
            suite.run(args, manifest)

    def test_second_interruption_is_cumulative_and_fresh(self):
        source, stream = self.recover()
        with self.assertRaisesRegex(ValueError, "incomplete reprofile"):
            self.retry(source, stream, capture=abort)
        root = self.f.root / "retry"
        failed = self.bill(root, source)
        later, updated = self.recover(root, source, failed, allow=False)
        result = self.replay(later, updated)
        self.handoff(result, later, self.u.actual + 16 * NS)
        self.assertEqual(self.u.events.count("screen settled"), 1)
        self.assertEqual(len(result["requests"]), 1)
        for key, value in (
            ("start_ns", r.cursor(source["leases"][-1]) - 1),
            ("lease_sha256", self.close["release_sha256"]),
            ("prior_sha256", digest({})),
        ):
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.recover(root, source, dict(failed, **{key: value}))
        with self.assertRaises(ValueError):
            self.replay(later, stream)
        changed = deepcopy(later)
        parent = changed["leases"][0]
        del parent[r.FAILURES][0]
        with self.assertRaisesRegex(ValueError, "changed allocation"):
            self.replay(
                changed, dict(updated, reprofile_failures_sha256=digest(parent[r.FAILURES]))
            )

    def test_edited_closed_lease_review_or_collector_fails(self):
        with self.assertRaises(ValueError):
            self.recover(closed=dict(self.close, release_sha256=None))
        src, stream = self.recover()
        for field, value in (
            ("reviewed_ns", self.close["end_ns"]),
            ("allow_retry", 1),
            ("attempt_sha256", digest("other")),
            ("review_sha256", self.close["lease_sha256"]),
        ):
            altered = deepcopy(src)
            records = altered["leases"][0][r.FAILURES]
            records[0]["review"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.replay(altered, dict(stream, reprofile_failures_sha256=digest(records)))
        (self.root / "after" / "receipt.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "collector evidence"):
            self.recover()

    def test_cli_builds_replay_inputs_only(self):
        def put(name, obj):
            path = self.f.root / name
            joint.save(path, obj)
            return str(path)

        args = [
            "recover-reprofile",
            str(self.root),
            "--screen-allocation",
            put("prior", self.src),
            "--screen-allocation-sha256",
            digest(self.src),
            "--closed",
            put("closed", self.close),
            "--closed-sha256",
            digest(self.close),
        ]
        out = self.f.root / "pending"
        with redirect_stdout(StringIO()) as text:
            self.assertEqual(joint.main(args + ["--out", str(out)]), 0)
        status = json.loads(text.getvalue())
        self.assertTrue(status["pending_review"])
        self.assertTrue(status["requires_joint_replay"])
        self.assertFalse((out / "decision.json").exists())
        review = dict(
            reviewed_ns=self.close["end_ns"] + 1,
            review_sha256=digest("approved"),
            allow_retry=False,
            attempt_sha256=status["attempt_sha256"],
        )
        target = self.f.root / "reviewed"
        argv = args + [
            "--review",
            put("review", review),
            "--review-sha256",
            digest(review),
            "--out",
            str(target),
        ]
        with redirect_stdout(StringIO()):
            joint.main(argv)
        source = joint.load(target / "allocation.json")
        receipt = joint.load(target / "recovered.json")
        self.assertEqual(self.replay(source, receipt)["decision"]["action"], "screening_pass")
        with self.assertRaisesRegex(ValueError, "missing review"):
            joint.main(argv[:-3] + [digest("other"), "--out", str(self.f.root / "wrong")])
