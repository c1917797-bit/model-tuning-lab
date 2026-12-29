"""Chronological equal-budget comparisons on temporary protocol fixtures only."""

import json
import unittest

import switch_holdout_cases as fixtures

SECOND = 10**9


class SharedBudget(unittest.TestCase):
    def setUp(self):
        self.f = fixtures.JointHoldout()
        self.addCleanup(self.f.doCleanups)
        self.f.setUp()

    def add(self, day, model, **kwargs):
        return self.f.add(day, model, implementation="active", **kwargs)

    def test_out_of_budget_failure_not_used_and_in_budget_failure_charged(self):
        a = self.add(1, "A")
        b = self.add(2, "B")
        c = self.add(3, "C", bad=True)
        bundle = self.f.account(c, b, a)
        original = self.f.report(accounting=bundle)
        short = self.f.report(accounting=bundle, budget_card_ns=40 * SECOND)
        limited = short.pop("budget")
        self.assertEqual(original, short)
        self.assertEqual(limited["charged_card_ns"], {a: 20 * SECOND, b: 20 * SECOND})
        self.assertEqual(limited["first_excluded"], c)
        self.assertEqual(limited["stop"], "budget_exhausted")
        self.assertEqual(limited["remaining_card_ns"], 0)
        self.assertEqual(limited["common"]["count"], 1)
        self.assertIsNone(limited["onboarding_hours"])
        zero = limited["strategies"]["zero"]
        self.assertEqual(zero["predicted"], 2)
        self.assertEqual(zero["attempt_card_ns"], 0)
        self.assertIsNone(zero["negative_transfer_rate"])
        full = self.f.report(accounting=bundle, budget_card_ns=60 * SECOND)["budget"]
        self.assertEqual(full["targets"], 3)
        self.assertEqual(full["spent_card_ns"], 60 * SECOND)
        self.assertEqual(full["stop"], "end_of_history")
        for key in ("nearest", "calibrated"):
            before, after = limited["strategies"][key], full["strategies"][key]
            self.assertEqual(before["negative_transfer_rate"], 0)
            self.assertEqual(before["attempt_card_ns"], 20 * SECOND)
            self.assertEqual(after["negative_transfer_rate"], 0.5)
            self.assertEqual(after["attempt_card_ns"], 40 * SECOND)
            self.assertEqual(after["negative_transfer_card_ns"], 20 * SECOND)
            self.assertEqual(after["scored"], 1)
        self.assertNotIn("events", json.dumps(full))

    def test_no_free_unreviewed_history_and_no_substitution_of_windows(self):
        a = self.add(1, "A", mixed=True)
        b = self.add(2, "B", mixed=True)
        c = self.add(3, "C", mixed=True)
        bundle = self.f.account(a, b, c)
        bundle["reviews"][b]["state"] = "pending"
        report = self.f.report(
            accounting=bundle, cases=self.f.cases.values(), budget_card_ns=100 * SECOND
        )
        self.assertAlmostEqual(report["trials"][1]["cost"]["window_card_seconds"], 3.12)
        budget = report["budget"]
        self.assertEqual(budget["stop"], "missing_reviewed_reservation")
        self.assertEqual(budget["first_excluded"], b)
        self.assertEqual(budget["charged_card_ns"], {a: 20 * SECOND})
        self.assertEqual(budget["common"]["count"], 0)
        self.assertEqual(budget["strategies"]["calibrated"]["attempts"], 0)
        for kwargs in ({}, dict(accounting=bundle, before="2026-11-12")):
            empty = self.f.report(budget_card_ns=100 * SECOND, **kwargs)["budget"]
            self.assertEqual(empty["targets"], 0)
            self.assertIsNone(empty["strategies"]["zero"]["coverage"])
            self.assertEqual(empty["first_excluded"], a)

    def test_one_card_ns_short_never_skips_to_cheaper_later_candidate(self):
        a = self.add(1, "A")
        b = self.add(2, "B")
        c = self.add(3, "C")
        bundle = self.f.account(a, b, c)
        row = bundle["entries"][1]
        row["reservation"]["events"][2]["ns"] += 1
        bundle["reviews"][b]["sha256"] = fixtures.digest(row)
        path = self.f.f.root / "private.json"
        path.write_text(json.dumps(bundle), encoding="utf-8")
        limit = 40 * SECOND + 4
        small = self.f.report(accounting=path, budget_card_ns=limit - 1)["budget"]
        self.assertEqual(small["stop"], "insufficient_budget")
        self.assertEqual(small["first_excluded"], b)
        self.assertEqual(small["spent_card_ns"], 20 * SECOND)
        enough = self.f.report(accounting=path, budget_card_ns=limit)["budget"]
        self.assertEqual(enough["spent_card_ns"], limit)
        self.assertEqual(enough["first_excluded"], c)
        row["reservation"]["events"][2]["ns"] -= 1
        with self.assertRaisesRegex(ValueError, "changed accounting record"):
            self.f.report(accounting=bundle, budget_card_ns=limit)

    def test_separate_leases_include_warmups_without_double_counting_wall(self):
        a = self.add(1, "A", mixed=True)
        bundle = self.f.account(a)
        row = bundle["entries"][0]
        start, _, _, end = row["reservation"]["events"]
        events = [start]
        for i in range(8):
            at = start["ns"] + i * 500_000_000
            events.append(dict(event="allocate", ns=at, cards=4))
            events.append(dict(event="release", ns=at + 250_000_000))
        row["reservation"]["events"] = [*events, end]
        bundle["reviews"][a]["sha256"] = fixtures.digest(row)
        result = self.f.report(accounting=bundle, budget_card_ns=8 * SECOND)
        self.assertEqual(result["budget"]["spent_card_ns"], 8 * SECOND)
        self.assertEqual(result["budget"]["targets"], 1)
        self.assertEqual(result["budget"]["strategies"]["nearest"]["abstained"], 1)

    def test_invalid_budget_empty_and_zero(self):
        for invalid in (-1, 0.0, False, "1"):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "budget"):
                self.f.report(budget_card_ns=invalid)
        self.assertEqual(self.f.report(budget_card_ns=1)["budget"]["stop"], "no_joint_history")
        a = self.add(1, "A")
        blocked = self.f.report(accounting=self.f.account(a), budget_card_ns=0)["budget"]
        self.assertEqual(blocked["stop"], "budget_exhausted")
        self.assertEqual(blocked["targets"], 0)


if __name__ == "__main__":
    unittest.main()
