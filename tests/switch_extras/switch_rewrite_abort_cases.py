"""Closed failed lease fixtures only. No engine, device, timing or approvals."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import switch_rewrite_usage_cases as usage_cases

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_rewrite_abort as abort
    from switch_trial import digest


def example_failures(plan, receipts, ledger, *, reviewed=False, previous=None):
    """Append one 100 ns failed rent in the fixture gap after this completed prefix."""
    if plan["scope"] != "fixture" or len(receipts) >= 4:
        raise ValueError("need unfinished fixture")
    step = len(receipts)
    spec = plan["arms"]["new_native"]
    clock = ledger["clock_sha256"] if ledger else digest("example clock")
    result = (
        deepcopy(previous)
        if previous is not None
        else dict(
            schema=abort.SCHEMA,
            plan_sha256=digest(plan),
            clock_sha256=clock,
            attempts=[],
            reviews=[],
        )
    )
    start = (ledger["leases"][-1]["end_ns"] if ledger else 0) + 10
    if previous is not None:
        if len(previous["reviews"]) != len(previous["attempts"]):
            raise ValueError("use a reviewed prior fixture")
        start = max(start, previous["reviews"][-1]["reviewed_ns"] + 10)
    tag = [step, len(result["attempts"])]
    lease = dict(
        lease_sha256=digest(["failed lease", tag]),
        clock_sha256=clock,
        hardware_sha256=spec["hardware_sha256"],
        devices=spec["devices"],
        start_ns=start,
        end_ns=start + 100,
        released=True,
        samples=[
            dict(
                arm="new_native" if step < 2 else "old_best",
                batch=1,
                round=0,
                sample_sha256=digest(["aborted sample", tag]),
                activation_sha256=None,
            )
        ],
    )
    attempt = dict(
        step=step,
        receipts_sha256=digest(list(map(digest, receipts))),
        ledger_sha256=digest(ledger) if ledger else None,
        failure_sha256=digest(["failure", tag]),
        reason="activation",
        failed_ns=start + 60,
        leases=[lease],
    )
    result["attempts"].append(attempt)
    if reviewed:
        result["reviews"].append(
            dict(
                attempt_sha256=digest(attempt),
                review_sha256=digest(["review", tag]),
                reviewed_ns=start + 110,
            )
        )
    return result


class AbortedLeases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = usage_cases.samples.sample_plan()
        for arm in cls.plan["arms"].values():
            arm["devices"] = 4
        cls.records = usage_cases._chain(cls.plan)

    def _prefix(self, n):
        rows = self.records[:n]
        return rows, usage_cases.example_ledger(self.plan, rows) if rows else None

    def test_incomplete_execution_is_chargeable_but_has_no_success(self):
        book = example_failures(self.plan, [], None)
        with self.assertRaisesRegex(ValueError, "receipt prefix"):
            abort.usage.verify(self.plan, [], None)
        partial = book["attempts"][0]["leases"][0]
        partial.update(samples=[], devices=7)
        result = abort.verify(self.plan, [], None, book)
        self.assertEqual((result["failure_count"], result["total_ns"]), (1, 700))
        self.assertTrue(result["pending_review"])
        self.assertFalse(result["retry_authorized"] or result["task_cost_evidence"])
        self.assertEqual(
            abort.verify(self.plan, [], None, book, previous=book)["incremental_ns"], 0
        )
        rows, ledger = self._prefix(1)
        ledger["leases"].append(
            dict(
                ledger["leases"][0],
                lease_sha256=digest("failed"),
                start_ns=10**12,
                end_ns=10**12 + 100,
                activations=[],
            )
        )
        with self.assertRaisesRegex(ValueError, "empty lease"):
            abort.usage.verify(self.plan, rows, ledger)

    def test_review_and_successful_retry_keep_prior_cost_once(self):
        previous = None
        for step in range(4):
            rows, ledger = self._prefix(step)
            pending = example_failures(self.plan, rows, ledger, previous=previous)
            used = abort.verify(self.plan, rows, ledger, pending, previous=previous)
            self.assertEqual(used["incremental_ns"], 400)
            self.assertEqual(used["total_ns"], 400 * (step + 1))
            done = example_failures(self.plan, rows, ledger, previous=previous, reviewed=True)
            reviewed = abort.verify(self.plan, rows, ledger, done, previous=pending)
            self.assertEqual(reviewed["incremental_ns"], 0)
            self.assertFalse(reviewed["pending_review"] or reviewed["retry_authorized"])
            rows, ledger = self._prefix(step + 1)
            with self.assertRaisesRegex(ValueError, "lacks prior"):
                abort.verify(self.plan, rows, ledger, pending)
            resumed = abort.verify(self.plan, rows, ledger, done, previous=done)
            self.assertEqual(resumed["total_ns"], 400 * (step + 1))
            self.assertEqual(resumed["incremental_ns"], 0)
            previous = done

    def test_multiple_leases_and_partial_batch_are_billed_once(self):
        book = example_failures(self.plan, [], None)
        attempt = book["attempts"][0]
        lease = attempt["leases"][0]
        lease["samples"][0]["activation_sha256"] = digest("activated")
        second = dict(
            lease,
            lease_sha256=digest("second lease"),
            start_ns=120,
            end_ns=(1 << 60) + 3,
            devices=9,
            samples=[
                dict(
                    arm="new_optimized",
                    batch=1,
                    round=0,
                    sample_sha256=digest("sample 2"),
                    activation_sha256=None,
                )
            ],
        )
        attempt["leases"].append(second)
        attempt.update(failed_ns=125, reason="oom")
        result = abort.verify(self.plan, [], None, book)
        self.assertEqual(result["total_ns"], 400 + (second["end_ns"] - 120) * 9)
        self.assertEqual(result["attempts"][0]["lease_count"], 2)
        second["start_ns"] = 109
        with self.assertRaises(ValueError):
            abort.verify(self.plan, [], None, book)
        second["start_ns"] = 120
        second["samples"][0]["round"] = 1
        with self.assertRaisesRegex(ValueError, "activation order"):
            abort.verify(self.plan, [], None, book)

    def test_no_reopening_or_backdating_review(self):
        sealed = example_failures(self.plan, [], None, reviewed=True)
        new = example_failures(self.plan, [], None, previous=sealed)
        self.assertEqual(
            abort.verify(self.plan, [], None, new, previous=sealed)["incremental_ns"], 400
        )
        for change in (
            lambda x: x["reviews"][0].update(reviewed_ns=110),
            lambda x: x["reviews"][0].update(reviewed_ns=130),
            lambda x: x["reviews"][0].update(attempt_sha256=digest("other attempt")),
            lambda x: x["attempts"][1]["leases"][0].update(start_ns=120),
            lambda x: x["reviews"].clear(),
        ):
            altered = deepcopy(new)
            change(altered)
            with self.assertRaises(ValueError):
                abort.verify(self.plan, [], None, altered)
        for change in (
            lambda x: x["reviews"][0].update(reviewed_ns=119),
            lambda x: x["reviews"][0].update(review_sha256=digest("replacement")),
            lambda x: x["attempts"][0]["leases"][0].update(devices=5),
        ):
            altered = deepcopy(new)
            change(altered)
            altered["reviews"][0]["attempt_sha256"] = digest(altered["attempts"][0])
            abort.verify(self.plan, [], None, altered)
            with self.assertRaisesRegex(ValueError, "sealed failures"):
                abort.verify(self.plan, [], None, altered, previous=sealed)
        with self.assertRaises(ValueError):
            abort.verify(self.plan, [], None, sealed, previous=new)

    def test_invalid_leases_bad_role_proofs_and_scope(self):
        for name, change in (
            ("empty", lambda b, a, lease, s: b.update(attempts=[])),
            ("plan", lambda b, a, lease, s: b.update(plan_sha256=digest("other"))),
            ("clock", lambda b, a, lease, s: lease.update(clock_sha256=digest("other"))),
            ("hardware", lambda b, a, lease, s: lease.update(hardware_sha256=digest("other"))),
            ("few", lambda b, a, lease, s: lease.update(devices=3)),
            ("bool", lambda b, a, lease, s: lease.update(devices=True)),
            ("empty-lease", lambda b, a, lease, s: a.update(leases=[])),
            ("unclosed", lambda b, a, lease, s: lease.update(released=False)),
            ("duration", lambda b, a, lease, s: lease.update(end_ns=10)),
            ("timestamp", lambda b, a, lease, s: a.update(failed_ns=lease["end_ns"])),
            ("alias", lambda b, a, lease, s: a.update(failure_sha256=lease["lease_sha256"])),
            ("reuse", lambda b, a, lease, s: s.update(activation_sha256=s["sample_sha256"])),
            ("wrong-arm", lambda b, a, lease, s: s.update(arm="old_best")),
            ("missing-proof", lambda b, a, lease, s: s.update(sample_sha256="0" * 64)),
            ("skip", lambda b, a, lease, s: a.update(step=1)),
            ("step-type", lambda b, a, lease, s: a.update(step=False)),
            ("receipt", lambda b, a, lease, s: a.update(receipts_sha256=digest("missing"))),
            ("ledger", lambda b, a, lease, s: a.update(ledger_sha256=digest("missing"))),
        ):
            book = example_failures(self.plan, [], None)
            attempt = book["attempts"][0]
            lease = attempt["leases"][0]
            change(book, attempt, lease, lease["samples"][0])
            with self.subTest(fault=name), self.assertRaises(ValueError):
                abort.verify(self.plan, [], None, book)
        cpu = dict(self.plan, scope="cpu_diagnostic")
        book = example_failures(self.plan, [], None)
        book["plan_sha256"] = digest(cpu)
        with self.assertRaisesRegex(ValueError, "successful prefix"):
            abort.verify(cpu, [], None, book)

    def test_cross_ledger_conflicts_and_no_bridge_through_held_slot(self):
        rows, ledger = self._prefix(1)
        prev = ledger["leases"][0]
        closed = prev["end_ns"]
        sample = prev["activations"][0]
        for change in (
            lambda a, lease: lease.update(lease_sha256=prev["lease_sha256"]),
            lambda a, lease: lease.update(start_ns=closed - 1),
            lambda a, lease: lease["samples"][0].update(sample_sha256=sample["activation_sha256"]),
            lambda a, lease: a.update(failure_sha256=sample["sample_sha256"]),
        ):
            book = example_failures(self.plan, rows, ledger)
            attempt = book["attempts"][0]
            change(attempt, attempt["leases"][0])
            with self.assertRaises(ValueError):
                abort.verify(self.plan, rows, ledger, book)
        book = example_failures(self.plan, rows, ledger, reviewed=True)
        rows, ledger = self._prefix(2)
        adjusted = deepcopy(ledger)
        adjusted["leases"][0]["start_ns"] -= 1
        with self.assertRaisesRegex(ValueError, "section binding"):
            abort.verify(self.plan, rows, adjusted, book)
        altered = deepcopy(book)
        altered["reviews"][0]["reviewed_ns"] = ledger["leases"][1]["start_ns"]
        with self.assertRaisesRegex(ValueError, "precede the next run"):
            abort.verify(self.plan, rows, ledger, altered)
        usage_cases._join(ledger)
        with self.assertRaisesRegex(ValueError, "unavailable"):
            abort.verify(self.plan, rows, ledger, book)

    def test_guard_after_failed_tail_and_internal_history_reuse(self):
        rows, ledger = self._prefix(2)
        book = example_failures(self.plan, rows, ledger)
        history = abort.usage.verify(self.plan, rows, ledger)
        expected = abort.verify(self.plan, rows, ledger, book)
        with patch.object(abort.usage, "verify", side_effect=AssertionError):
            self.assertEqual(abort._verified(self.plan, rows, ledger, book, history), expected)
        damaged = deepcopy(rows)
        damaged[1]["batches"][0]["rounds"][0][0]["groups"][0]["requests"][0]["empty"] = True
        updated = usage_cases.example_ledger(self.plan, damaged)
        book = example_failures(self.plan, damaged, updated)
        with self.assertRaisesRegex(ValueError, "unavailable"):
            abort.verify(self.plan, damaged, updated, book)
        with self.assertRaisesRegex(ValueError, "different verified usage"):
            abort._verified(self.plan, damaged, updated, book, history)
