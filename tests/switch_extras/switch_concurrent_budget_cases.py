"""Reconcile fixed-width receipts with an independent, still unspent service reserve."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_rewrite_budget_cases as paid
    import switch_rewrite_concurrent_cases as online
    import switch_rewrite_task_cases as tasks
    import switch_rewrite_history as history
    import switch_screen_reprofile as reprofile
    from switch_rewrite_budget_cases import budget, digest


class ConcurrentBudget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plan = online.fixture()
        p = plan.pop("preflight")
        settings = dict(
            aliases={n: online.alias(n) for n in plan["arms"]},
            session_s=30,
            cleanup_s=5,
            timeout_s=2,
        )
        p["profiles"]["new"]["concurrent_validation"] = settings
        plan["preflight"] = online.prep._build(plan, p["profiles"], p["tokens"], p["manifests"])
        cls.entry = dict(plan=plan, price=paid.example_price(plan))
        cls.report = budget.cost.estimate(**cls.entry)
        cls.book = budget.book([cls.entry])
        cls.key, cls.quote = next(iter(cls.book["quotes"].items()))
        cls.approval = online.approved(plan)
        cls.service = 48 * 30 * 4 * 10**9
        cls.fixed = cls.report["total_ns"]
        cls.limit = cls.service + cls.fixed
        cls.cfg = p["profiles"]["configs"]["new_optimized"]
        cls.case = dict(
            p["profiles"]["new"],
            price=dict(card_seconds=10_000),
            rewrite_reserves_sha256=digest(cls.book),
        )

    def test_book_and_external_case_require_the_same_contract(self):
        def attach(case, book):
            items = {self.key: dict(settings=self.cfg)}
            budget.attach(case, dict(scope="offline"), items, book)
            return items[self.key]["rewrite_reserve"]

        self.assertEqual(attach(self.case, self.book), self.quote)
        omitted = self.case.copy()
        settings = omitted.pop("concurrent_validation")
        for case in (omitted, dict(omitted, concurrent_validation=dict(settings, timeout_s=3))):
            with self.assertRaises(ValueError):
                attach(case, self.book)
        plain = online.fixture()
        old = budget.book([dict(plan=plain, price=paid.example_price(plain))])
        with self.assertRaises(ValueError):
            attach(dict(self.case, rewrite_reserves_sha256=digest(old)), old)
        self.assertNotIn(
            "concurrent_reserve_ns", attach(dict(omitted, rewrite_reserves_sha256=digest(old)), old)
        )
        self.assertEqual(self.quote["total_ns"], self.fixed)
        self.assertEqual(self.quote["concurrent_reserve_ns"], self.service)
        self.assertEqual(self.quote["concurrent_review_sha256"], digest(self.approval))

    def test_handoff_and_reprofile_cannot_consume_reserved_card_time(self):
        request = dict(candidate=self.key, treatment=self.cfg)
        row = dict(
            candidate=self.key,
            screening_pass=True,
            hard_failures=[],
            screen_usage=dict(charged_ns=11),
        )

        def handoff(limit):
            screen = dict(
                screen_charges_ns=[11],
                spent_ns=11,
                limit_ns=limit + 11,
                remaining_ns=limit,
                rewrite_reserved=True,
                measured_lease=False,
            )
            validation = dict(self.quote, candidate=self.key, available_ns=limit, deficit_ns=0)
            decision = dict(
                action="screening_pass", screen_budget=screen, rewrite_validation=validation
            )
            result = dict(
                decision=decision, observations=[row], requests=[request], best_screened=self.key
            )
            budget._handoff(result, **self.entry, report=self.report, limit_ns=limit)
            return result

        result = handoff(self.limit)
        decision = result["decision"]
        decision["screen_budget"].update(
            overrun_ns=0, settlement=dict(actual_ns=[11], charged_ns=[11])
        )
        for action in ("screen", "screening_pass"):
            decision["action"] = action
            test = reprofile.admission(
                dict(price=dict(reprofile_s=1)), request, result, lambda: None
            )
            self.assertEqual(test["reason"], "insufficient_reprofile_budget")
            self.assertEqual(test["free_ns"], 0)
        with self.assertRaises(ValueError):
            handoff(self.limit - 1)

    def test_standalone_account_funds_all_sessions_even_without_a_screen(self):
        under = budget.account(**self.entry, limit_ns=self.limit - 1)
        self.assertEqual(under["shortfall_ns"], 1)
        self.assertIn("budget", under["reasons"])
        initial = budget.account(**self.entry, limit_ns=self.limit)
        self.assertEqual(initial["concurrent_reserve_ns"], self.service)
        self.assertEqual(initial["concurrent_review_sha256"], digest(self.approval))
        self.assertEqual(initial["outstanding_ns"], self.limit)
        self.assertEqual(initial["paid_ns"], 0)
        self.assertEqual(initial["quote"], self.report)
        self.assertFalse(initial["service_evidence"])
        self.assertTrue(initial["fits_full_protocol"])

    def test_standalone_continuation_rejects_lost_or_changed_review(self):
        args = dict(self.entry, limit_ns=self.limit)
        previous = budget.account(**args)
        current = budget.account(**args, previous_account=previous)
        self.assertEqual(current["incremental_paid_ns"], 0)
        lost = previous.copy()
        lost.pop("concurrent_review_sha256")
        for stale in (
            lost,
            dict(previous, concurrent_review_sha256=digest("different service script")),
            dict(previous, concurrent_reserve_ns=self.service - 1),
        ):
            with self.assertRaisesRegex(ValueError, "different prior concurrent"):
                budget.account(**args, previous_account=stale)

    def test_later_savings_cannot_erase_a_one_ns_intermediate_deficit(self):
        plan = self.entry["plan"]
        receipts = paid.receipts(plan)
        ledger = tasks.closed(paid.example_ledger(plan, receipts))
        first = ledger["leases"][0]
        # Spend four extra card-ns after reserving three spare. Later sections are cheap.
        first["end_ns"] = first["start_ns"] + budget._amounts(self.report)[0] // 4 + 1
        args = dict(self.entry, limit_ns=self.limit + 3, receipts=receipts, ledger=ledger)
        bill = tasks.run(args, tasks.register(args, args["limit_ns"]))
        self.assertEqual(bill["task"]["prior_shortfall_ns"], 1)
        self.assertIn("previous_task_budget", bill["reasons"])
        self.assertEqual(bill["task"]["shortfall_ns"], 0)
        self.assertEqual(bill["task"]["actual_ns"], bill["paid_ns"])
        self.assertEqual(bill["outstanding_ns"], self.service)
        self.assertEqual(bill["task"]["outstanding_ns"], self.service)
        self.assertEqual(
            bill["task"]["available_for_benchmark_ns"], self.fixed + 3 - bill["paid_ns"]
        )
        self.assertEqual(bill["completed_sections"], 4)
        self.assertIsNone(bill["next_section"])
        self.assertEqual(bill["next_section_ns"], 0)
        self.assertFalse(bill["service_evidence"])

    def test_history_peak_is_additive_only_to_the_unspent_matrix(self):
        quote = deepcopy(self.quote)
        amounts = budget._amounts(self.report)
        costs = dict(closed_ns=[amounts[0] + 7], failed_ns=[0] * 4)
        history.protect(
            quote,
            amounts,
            [dict(observation=dict(plan_sha256=quote["plan_sha256"], section_costs=costs))],
        )
        self.assertEqual(quote["total_ns"], self.fixed + 7)
        bill = budget.account(**self.entry, limit_ns=self.limit + 6)
        self.assertEqual(budget.task._prefix(bill, amounts, self.limit + 6, validation=quote), 1)
        self.assertEqual(budget.task._prefix(bill, amounts, self.limit + 7, validation=quote), 0)


if __name__ == "__main__":
    unittest.main()
