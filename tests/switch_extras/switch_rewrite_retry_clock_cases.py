"""Synthetic monotonic clocks for the paid prefix. Never activate an engine."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import switch_rewrite_task_cases as tasks

budget, paid, digest = tasks.budget, tasks.paid, tasks.digest
SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")


class RetryClock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as root:
            (entry,) = paid.checked_entries(Path(root), chunks=(512,))
        cls.plan = entry["plan"]
        cls.price = entry["price"]
        cls.main = paid.receipts(cls.plan)[0]

    def setUp(self):
        path = patch.object(sys, "path", [SCRIPTS, *sys.path])
        path.start()
        self.addCleanup(path.stop)

    def inputs(self, *, completed=False, reviewed=None):
        rows = [self.main] if completed else []
        ledger = tasks.closed(paid.example_ledger(self.plan, rows)) if rows else None
        failures = None
        if reviewed is not None:
            failures = paid.example_failures(self.plan, rows, ledger, reviewed=True)
            attempt = tasks.closed(failures["attempts"][0])
            failures["reviews"][0].update(attempt_sha256=digest(attempt), reviewed_ns=reviewed)
        args = dict(
            plan=self.plan,
            price=self.price,
            limit_ns=10**18,
            receipts=rows,
            ledger=ledger,
            failures=failures,
        )
        manifest = tasks.register(args, args["limit_ns"])
        return dict(args, task_manifest=manifest, task_sha256=digest(manifest))

    def dispatch(self, args, now, allowed):
        # Keep the full replay and diagnostic flags. Exercise just the dispatch
        # boundary by substituting the caller-owned collector with a sentinel.
        original = budget.account
        calls = []

        def checked(*a, **kw):
            result = original(*a, **kw)
            self.assertEqual(result["scope"], "fixture")
            self.assertEqual(result["reasons"], ["diagnostic_only"])
            self.assertFalse(result["eligible_for_review"])
            calls.append(result)
            return dict(result, eligible_for_review=True)

        with (
            patch.object(budget, "time", SimpleNamespace(perf_counter_ns=lambda: now)),
            patch.object(budget, "account", side_effect=checked),
            patch.object(budget.workload, "collect") as collect,
        ):
            if allowed:
                budget.collect_next(**args, activate=self.fail)
                collect.assert_called_once()
            else:
                with self.assertRaisesRegex(ValueError, "clock"):
                    budget.collect_next(**args, activate=self.fail)
                collect.assert_not_called()
        self.assertEqual(len(calls), 1)
        return calls[0]

    def test_strict_review_boundary_matches_later_reconciliation(self):
        # The sample's first successful lease starts at 960, after the failed
        # lease [10,110). Compare dispatch with post-hoc retry acceptance.
        ledger = tasks.closed(paid.example_ledger(self.plan, [self.main]))
        self.assertEqual(ledger["leases"][0]["start_ns"], 960)
        for review in (959, 960, 1001):
            with self.subTest(review=review):
                args = self.inputs(reviewed=review)
                result = self.dispatch(args, 960, review < 960)
                self.assertEqual(result["failure_ns"], 400)

                def replay():
                    return budget.abort.verify(self.plan, [self.main], ledger, args["failures"])

                if review < 960:
                    self.assertEqual(replay()["total_ns"], 400)
                else:
                    with self.assertRaisesRegex(ValueError, "precede the next run"):
                        replay()

    def test_prior_lease_release_can_touch_the_next_start(self):
        args = self.inputs(completed=True)
        end = args["ledger"]["leases"][-1]["end_ns"]
        self.dispatch(args, end - 1, False)
        self.dispatch(args, end, True)

    def test_tail_retry_must_wait_for_review_after_the_successful_main(self):
        end = self.inputs(completed=True)["ledger"]["leases"][-1]["end_ns"]
        reviewed = end + 300
        args = self.inputs(completed=True, reviewed=reviewed)
        self.dispatch(args, reviewed, False)
        result = self.dispatch(args, reviewed + 1, True)
        self.assertEqual(result["next_section"], ["front", "coverage"])
        self.assertEqual(result["paid_ns"], result["completed_ns"] + 400)

    def test_diagnostic_and_screen_review_have_strict_boundaries_too(self):
        # Isolate the arithmetic on already reconciled monotonic fields.
        released = dict(leases=[dict(end_ns=150)])
        self.assertEqual(budget._not_before_ns(released, None, None, dict(reviewed_ns=160)), 161)
        retry = dict(end_ns=150, review=dict(reviewed_ns=180))
        screening = dict(leases=[dict(end_ns=100, reprofile_failures=[retry])])
        self.assertEqual(budget._not_before_ns(released, None, screening, None), 181)

    def test_offline_account_has_no_now_and_rejects_unrelated_clock(self):
        args = self.inputs(reviewed=1001)
        now = Mock(side_effect=AssertionError("offline replay read the current clock"))
        with patch.object(budget, "time", SimpleNamespace(perf_counter_ns=now)):
            result = budget.account(**args)
            self.assertFalse(result["failures"]["pending_review"])
            self.assertEqual(result["failure_ns"], 400)
            other = dict(args["task_manifest"], clock_sha256=digest("unrelated clock"))
            with self.assertRaisesRegex(ValueError, "clock"):
                budget.account(**dict(args, task_manifest=other, task_sha256=digest(other)))
            now.assert_not_called()


if __name__ == "__main__":
    unittest.main()
