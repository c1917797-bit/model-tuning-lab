"""Cross-directory profile retries using real preflight and synthetic worker records."""

from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from switch_rewrite_msprof_cases import (
    build,
    checked_entries,
    digest,
    joint,
    link,
    make_case,
    probe,
    traced_fixture,
)
from switch_rewrite_probe_usage_cases import CLOCK, closed, rechain


series, usage = probe.series, probe.usage
BUDGET = digest("one reviewed profile allocation")


def save(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


def seal(root, req, events, lease, at):
    save(root / series.BILL, lease)
    target = digest([digest(req), digest(events), digest(lease)])
    review = dict(
        attempt_sha256=target, review_sha256=digest(["review", root.name]), reviewed_ns=at
    )
    save(root / series.REVIEW, review)
    return review


def rewrite(root, events):
    (root / usage.FILE).write_text(
        "".join(json.dumps(e) + "\n" for e in rechain(events)), encoding="utf-8"
    )


class Series(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.plan, cls.receipts = traced_fixture(checked_entries(cls.root)[0]["plan"])
        cls.bundle = build(cls.root, cls.plan, cls.receipts)
        cls.template = cls.bundle["request"]
        cls.quote = cls.template["quoted_ns"]
        cls.first = cls.template["schedule"][0]["card_ns"]["new_native"]

    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=self.root)
        self.addCleanup(temp.cleanup)
        self.parent = Path(temp.name)
        self.a, self.b, self.c = (self.parent / f"pass{i}" for i in (1, 2, 3))
        for root in (self.a, self.b, self.c):
            root.mkdir()
        self.req = dict(
            self.template, budget_sha256=BUDGET, folder_sha256=series.directory_id(self.parent)
        )

    def fail_pass(self, folder, start=10, *, activation=True, idle=1):
        prior = series.before(self.req, folder, CLOCK)
        with usage.journal(folder, prior.request, CLOCK, history=prior) as log:
            log.write("begin", index=0, started_ns=start, sample_sha256=digest(["sample", start]))
            if activation:
                log.write("active", activation_sha256=digest(["engine", start]))
                log.write("release", released_ns=start + 10)
                log.write("stop", reason="export", observed_ns=start + 40)
            else:
                log.write("stop", reason="activation", observed_ns=start + 10)
        events = usage.read(folder)
        lease = closed(
            self.req,
            events,
            start_ns=start - idle,
            end_ns=start + 20,
            lease_sha256=digest(["lease", start]),
            release_sha256=digest(["receipt", start]),
        )
        review = seal(folder, self.req, events, lease, start + 50)
        return events, lease, review

    def begin(self, folder, pin):
        audit = link.Replay(self.req, folder)
        return probe._begin(audit, self.fail, self.fail, {}, 120, CLOCK, pin)

    def test_exact_quote_first_failure_prevents_reset_or_second_callback(self):
        self.req["limit_ns"] = self.quote
        initial = series.balance(self.req, self.a, CLOCK)
        self.assertTrue(initial["fits"])
        self.assertFalse(initial["retry_authorized"])
        # With no slack even one nanosecond of earlier allocation is a
        # distinct budget violation. Isolate the subsequent retry decision.
        self.fail_pass(self.a, activation=False, idle=0)
        retry = series.balance(self.req, self.b, CLOCK)
        self.assertFalse(retry["fits"])
        self.assertEqual(
            (retry["previous_charged_ns"], retry["deficit_ns"]), (self.first, self.first)
        )
        with self.assertRaisesRegex(ValueError, "cumulative"):
            self.begin(self.b, retry["history_sha256"])
        self.assertFalse((self.b / usage.FILE).exists())
        with self.assertRaisesRegex(ValueError, "already claimed"):
            self.begin(self.a, initial["history_sha256"])
        with tempfile.TemporaryDirectory() as other:
            moved = Path(other) / "pass1"
            moved.mkdir()
            with self.assertRaisesRegex(ValueError, "budget directory"):
                self.begin(moved, initial["history_sha256"])

    def test_idle_lease_before_initial_draw_is_retained_and_cannot_fund_retry(self):
        self.req["limit_ns"] = self.quote
        _, bill, _ = self.fail_pass(self.a, activation=False)
        result = series.inspect(self.req, self.a, ledger=bill)
        self.assertEqual(result["prefix_deficit_ns"], 6)
        self.assertEqual(result["lease_card_ns"], 126)
        self.assertEqual(result["overrun_ns"], 0)
        with self.assertRaisesRegex(ValueError, "invalid profile"):
            series.balance(self.req, self.b, CLOCK)

    def test_two_retries_charge_previous_reservations_once_and_preserve_full_quote(self):
        self.req["limit_ns"] = self.quote + 2 * self.first
        self.fail_pass(self.a)
        self.fail_pass(self.b, start=110, activation=False)
        x = series.balance(self.req, self.c, CLOCK)
        y = series.balance(self.req, self.c, CLOCK)
        self.assertEqual(x, y)
        self.assertEqual(x["remaining_ns"], self.quote)
        self.assertEqual(x["previous_attempts"], 2)
        self.assertEqual(x["previous_lease_card_ns"], 252)
        self.assertEqual(x["previous_charged_ns"], 2 * self.first)
        self.assertEqual(x["deficit_ns"], 0)

    def test_second_pass_cannot_start_during_post_release_export_or_review(self):
        self.fail_pass(self.a)
        # Pass 1 lease ends at 30, export fails at 50, review at 60.
        with self.assertRaisesRegex(ValueError, "unexpected or unaffordable"):
            self.fail_pass(self.b, start=42)
            series.balance(self.req, self.c, CLOCK)

    def test_lease_begin_and_review_must_separately_follow_prior_attempt(self):
        self.fail_pass(self.a)
        events, ledger, _ = self.fail_pass(self.b, start=110)
        ledger["leases"][0]["start_ns"] = 60
        seal(self.b, self.req, events, ledger, 160)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            series.balance(self.req, self.c, CLOCK)

    def test_invalid_prior_requires_release_review_and_pinned_request(self):
        events, ledger, review = self.fail_pass(self.a)
        pin = series.balance(self.req, self.b, CLOCK)["history_sha256"]
        for key, val in (
            ("reviewed_ns", 40),
            ("reviewed_ns", 50),
            ("reviewed_ns", True),
            ("attempt_sha256", digest("unrelated")),
            ("review_sha256", ledger["leases"][0]["release_sha256"]),
        ):
            save(self.a / series.REVIEW, dict(review, **{key: val}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                series.balance(self.req, self.b, CLOCK)
        save(self.a / series.REVIEW, review)
        with self.assertRaises(ValueError):
            series.balance(dict(self.req, limit_ns=self.req["limit_ns"] + 1), self.b, CLOCK)
        with self.assertRaises(ValueError):
            series.balance(self.req, self.b, digest("unrelated clock"))
        with self.assertRaisesRegex(ValueError, "externally"):
            self.begin(self.b, digest("stale pin"))
        with patch.object(probe, "time") as timer:
            timer.perf_counter_ns.return_value = 60
            with self.assertRaisesRegex(ValueError, "precede activation"):
                self.begin(self.b, pin)
        # Even a self-consistent replacement of the journal, lease and review
        # fails against the previously retained independent prefix.
        events[-1]["observed_ns"] += 1
        rewrite(self.a, events)
        ledger["journal_sha256"] = digest(events)
        seal(self.a, self.req, events, ledger, 61)
        with self.assertRaisesRegex(ValueError, "externally"):
            self.begin(self.b, pin)
        self.assertFalse((self.b / usage.FILE).exists())

    def test_global_identity_set_rejects_reuse_across_attempts_and_roles(self):
        first, bill, review = self.fail_pass(self.a)
        second, other, _ = self.fail_pass(self.b, start=110)
        for key, v in (
            ("lease_sha256", bill["leases"][0]["lease_sha256"]),
            ("release_sha256", bill["leases"][0]["release_sha256"]),
            ("activation_sha256", first[2]["activation_sha256"]),
            ("sample_sha256", first[1]["sample_sha256"]),
            ("lease_sha256", review["review_sha256"]),
            ("sample_sha256", first[2]["activation_sha256"]),
        ):
            rows, ledger = deepcopy(second), deepcopy(other)
            if key == "activation_sha256":
                rows[2][key] = v
            elif key == "sample_sha256":
                rows[1][key] = v
                ledger["leases"][0]["samples"] = [v]
            else:
                ledger["leases"][0][key] = v
            rewrite(self.b, rows)
            ledger["journal_sha256"] = digest(rows)
            seal(self.b, self.req, rows, ledger, 160)
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "reused"):
                series.balance(self.req, self.c, CLOCK)

    def test_truncation_or_wrong_history_cannot_be_replayed_as_a_new_pass(self):
        events, ledger, _ = self.fail_pass(self.a)
        second, bill, _ = self.fail_pass(self.b, start=110)
        with self.assertRaisesRegex(ValueError, "history"):
            usage.verify(self.req, second, ledger=bill)
        rewrite(self.a, events[:-2])
        with self.assertRaises(ValueError):
            series.balance(self.req, self.c, CLOCK)
        ledger["journal_sha256"] = digest(events[:-2])
        seal(self.a, self.req, events[:-2], ledger, 60)
        with self.assertRaisesRegex(ValueError, "history"):
            series.balance(self.req, self.c, CLOCK)

    def test_original_engine_collector_stops_on_second_begin_when_carry_spends_slack(self):
        self.req["limit_ns"] = self.quote + self.first
        self.fail_pass(self.a)
        pin = series.balance(self.req, self.b, CLOCK)["history_sha256"]
        first = self.bundle["records"][0]
        arm = first["arm"]
        calls = []

        @contextmanager
        def enter(name, spec, sample):
            calls.append(name)
            state = dict(
                arm,
                released=False,
                prefix_cache=False,
                add_special_tokens=False,
                apply_chat_template=False,
            )
            try:
                yield state, None
            finally:
                state["released"] = True

        def run(plan, name, groups, raw, activate, *args, **kwargs):
            with activate(name, plan["arms"][name], arm["sample_sha256"]):
                return arm

        for raw in self.root.glob("kernel_details_*.csv"):
            (self.b / raw.name).write_bytes(raw.read_bytes())
        audit = link.Replay(self.req, self.b)
        with (
            patch.object(probe.capture, "_arm", side_effect=run),
            patch.object(probe, "time") as timer,
        ):
            timer.perf_counter_ns.side_effect = [80, first["started_ns"], self.first]
            with self.assertRaisesRegex(ValueError, "remaining profiling budget"):
                probe._begin(audit, enter, lambda *_: first["export"], {}, 120, CLOCK, pin)
        self.assertEqual(calls, ["new_native"])
        row = series.inspect(self.req, self.b)
        self.assertEqual(row["status"], "budget")
        self.assertEqual(row["previous_charged_ns"], self.first)
        self.assertIsNone(row["remaining_ns"])

    def test_shared_lease_cannot_cover_a_known_deficit_before_the_next_start(self):
        self.req["limit_ns"] = self.quote + 1
        events, bill, _ = self.fail_pass(self.a)
        rows = events[:-1]
        rows.extend(
            [
                dict(kind="accept", record_sha256=digest("good")),
                dict(kind="begin", index=1, started_ns=self.first, sample_sha256=digest("second")),
                dict(kind="stop", reason="activation", observed_ns=self.first + 10),
            ]
        )
        rewrite(self.a, rows)
        lease = bill["leases"][0]
        lease.update(
            start_ns=10, end_ns=self.first + 20, samples=lease["samples"] + [digest("second")]
        )
        bill["journal_sha256"] = digest(rows)
        seal(self.a, self.req, rows, bill, self.first + 30)
        report = series.inspect(self.req, self.a, ledger=bill)
        self.assertGreater(report["prefix_deficit_ns"], 0)
        self.assertEqual(report["overrun_ns"], 0)
        with self.assertRaisesRegex(ValueError, "invalid profile"):
            series.balance(self.req, self.b, CLOCK)
        # The same overspend in a *closed* first lease cannot be ignored either.
        lease.update(end_ns=self.first - 1, samples=lease["samples"][:1])
        bill["leases"].append(
            dict(
                lease,
                lease_sha256=digest("lease 2"),
                release_sha256=digest("release 2"),
                start_ns=self.first,
                end_ns=self.first + 20,
                samples=[digest("second")],
            )
        )
        save(self.a / series.BILL, bill)
        self.assertGreater(series.inspect(self.req, self.a, ledger=bill)["prefix_deficit_ns"], 0)

    def record_pass(self, folder, prior, *, finish=True):
        records = self.bundle["records"]
        with usage.journal(folder, prior.request, CLOCK, history=prior) as log:
            for i, rec in enumerate(records):
                log.write(
                    "begin",
                    index=i,
                    started_ns=rec["started_ns"],
                    sample_sha256=rec["arm"]["sample_sha256"],
                )
                log.write("active", activation_sha256=rec["arm"]["activation_sha256"])
                log.write("release", released_ns=rec["released_ns"])
                log.write("accept", record_sha256=digest(rec))
            if finish:
                log.write("done")
        return usage.read(folder)

    def test_interrupted_after_final_accept_cannot_reopen_profile_budget(self):
        prior = series.before(self.req, self.a, CLOCK)
        events = self.record_pass(self.a, prior, finish=False)
        self.assertEqual(events[-1]["kind"], "accept")
        count = len(self.bundle["records"])
        # Keep a closed, affordable bill and an independent review for both cases.
        # Only the last accepted export separates a retry from duplicate collection.
        for accepted in (count - 1, count):
            with self.subTest(accepted=accepted):
                prefix = events[:-1] if accepted < count else events
                rewrite(self.a, prefix)
                bill = closed(self.req, prefix, start_ns=100, end_ns=10**14)
                seal(self.a, self.req, prefix, bill, 10**14 + 1)
                result = series.inspect(self.req, self.a, ledger=bill)
                self.assertEqual(result["status"], "interrupted")
                self.assertEqual((result["attempts"], result["accepted"]), (count, accepted))
                self.assertFalse(result["performance_evidence"] or result["retry_authorized"])
                self.assertGreater(result["remaining_ns"], self.quote)
                self.assertEqual(result["lease_card_ns"], 6 * (10**14 - 100))
                reviewed = series.inspect(self.req, self.a, ledger=bill, reviewed=True)
                self.assertEqual(reviewed["charged_floor_ns"], result["charged_floor_ns"])
                self.assertEqual(reviewed["status"], "interrupted")
                self.assertFalse(reviewed["performance_evidence"] or reviewed["retry_authorized"])
                self.assertEqual(
                    reviewed["diagnostic_review_sha256"], digest(joint.load(self.a / series.REVIEW))
                )
                with self.assertRaisesRegex(ValueError, "stopped journal"):
                    series.inspect(self.req, self.a, ledger=bill, records=self.bundle["records"])
                if accepted < count:
                    balance = series.balance(self.req, self.b, CLOCK)
                    self.assertTrue(balance["fits"])
                    self.assertFalse(balance["retry_authorized"])
                    self.assertEqual(balance["previous_charged_ns"], result["charged_floor_ns"])
                else:
                    with self.assertRaisesRegex(ValueError, "completed"):
                        series.balance(self.req, self.b, CLOCK)
                    with self.assertRaisesRegex(ValueError, "completed"):
                        self.begin(self.b, prior.pin)
                    self.assertFalse((self.b / usage.FILE).exists())

    def test_cli_and_complete_replay_are_bound_to_previous_failure_and_current_bill(self):
        path = self.parent / "request.json"
        files = []
        for key in ("plan", "price"):
            file = self.parent / (key + ".json")
            save(file, self.req[key])
            files.append(str(file))
        with redirect_stdout(StringIO()):
            joint.main(
                [
                    "rewrite",
                    "profile-plan",
                    *files,
                    "--limit-ns",
                    str(self.req["limit_ns"]),
                    "--overhead-ns",
                    str(self.req["overhead_ns"]),
                    "--budget-sha256",
                    BUDGET,
                    "--out",
                    str(path),
                ]
            )
        self.assertEqual(digest(joint.load(path)), digest(self.req))
        _, _, review = self.fail_pass(self.a)
        out = self.parent / "remaining.json"
        with redirect_stdout(StringIO()):
            joint.main(
                [
                    "rewrite",
                    "profile-balance",
                    str(path),
                    str(self.b),
                    "--clock-sha256",
                    CLOCK,
                    "--out",
                    str(out),
                ]
            )
        prior = series.before(self.req, self.b, CLOCK)
        self.assertEqual(prior.pin, joint.load(out)["history_sha256"])
        bundle = deepcopy(self.bundle)
        bundle["request"] = self.req
        events = self.record_pass(self.b, prior)
        bundle["journal"] = events
        bill = closed(self.req, events, start_ns=100, end_ns=10**14)
        bundle["leases"] = bill
        save(self.b / series.BILL, bill)
        for raw in self.root.glob("kernel_details_*.csv"):
            (self.b / raw.name).write_bytes(raw.read_bytes())
        save(self.b / probe.MANIFEST, bundle)
        result = link.replay(bundle, self.b)
        self.assertTrue(result["lease_verified"])
        self.assertEqual(result["previous_attempts"], 1)
        self.assertEqual(result["total_charged_ns"], self.first + result["charged_floor_ns"])
        self.assertEqual(result["total_lease_card_ns"], 126 + result["lease_card_ns"])
        self.assertEqual(result["prefix_deficit_ns"], 0)
        self.assertEqual(link.profile(make_case(bundle), self.b)["dominant"], "compute")
        with self.assertRaisesRegex(ValueError, "completed"):
            seal(self.b, self.req, events, bill, 10**14 + 1)
            series.balance(self.req, self.c, CLOCK)
        save(self.a / series.REVIEW, dict(review, reviewed_ns=61))
        with self.assertRaisesRegex(ValueError, "history"):
            link.profile(make_case(bundle), self.b)
