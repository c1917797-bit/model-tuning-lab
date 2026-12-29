"""Expired training evidence is paid once, without becoming an evaluation target."""

import json
import unittest

import switch_holdout_cases as fixture


LEASE = 4 * 5 * 10**9  # Four cards, five synthetic seconds per reservation.


class HistoryCost(unittest.TestCase):
    def setUp(self):
        self.data = fixture.JointHoldout()
        self.data.setUp()
        self.addCleanup(self.data.doCleanups)

    def add(self, day, model, *, source=False, **kw):
        key = self.data.add(day, model, implementation="active", **kw)
        if source:
            path = self.data.f.ledger
            ledger = json.loads(path.read_text())
            ledger[key]["review_by"] = "2026-11-06"
            path.write_text(json.dumps(ledger))
        return key

    def replay(self, account, budget):
        return self.data.report(before="2026-11-13", accounting=account, budget_card_ns=budget)

    def test_reused_source_and_previously_paid_target_each_cost_one_lease(self):
        source = self.add(1, "A", source=True)
        first = self.add(3, "B")
        second = self.add(5, "C")
        report = self.replay(self.data.account(source, first, second), 3 * LEASE)
        self.assertEqual(list(report["history_only"]), [source])
        entry = report["history_only"][source]
        self.assertEqual(entry["id"], source)
        self.assertEqual(entry["review_by"], "2026-11-06")
        self.assertEqual(entry["cost"]["total_card_seconds"], 20)
        self.assertEqual([r["id"] for r in report["trials"]], [first, second])
        self.assertEqual(report["trials"][1]["train_ids"], [source, first])
        paid = report["budget"]
        self.assertEqual(paid["targets"], 2)
        self.assertEqual(paid["common"]["count"], 2)
        self.assertEqual(paid["charged_card_ns"], {k: LEASE for k in (source, first, second)})
        self.assertEqual(paid["history_card_ns"], {source: LEASE})
        self.assertEqual(paid["history_first_used_by"], {source: first})
        self.assertEqual(paid["history_spent_card_ns"], LEASE)
        self.assertEqual(paid["target_spent_card_ns"], 2 * LEASE)
        self.assertIsNone(paid["shortfall_card_ns"])
        self.assertEqual(paid["spent_card_ns"], 3 * LEASE)
        self.assertEqual(paid["strategies"]["calibrated"]["attempts"], 2)
        self.assertEqual(paid["strategies"]["calibrated"]["attempt_card_ns"], 2 * LEASE)
        for groups in paid["slices"]["by"].values():
            self.assertEqual(sum(r["spent_card_ns"] for r in groups.values()), 2 * LEASE)

    def test_exact_veto_costs_once_even_when_transfer_abstains(self):
        transition = fixture.digest("shared implementation")
        bad = self.add(1, "A", source=True, bad=True, transition=transition)
        target = self.add(3, "A", transition=transition)
        report = self.replay(self.data.account(bad, target), 2 * LEASE)
        trial = report["trials"][0]
        self.assertEqual(trial["blocked_by"], [bad])
        self.assertEqual(trial["exact_ids"], [bad])
        paid = report["budget"]
        self.assertEqual(paid["targets"], 1)
        self.assertEqual(paid["strategies"]["calibrated"]["attempts"], 0)
        self.assertEqual(paid["history_card_ns"], {bad: LEASE})
        self.assertEqual(paid["spent_card_ns"], 2 * LEASE)

    def test_one_tick_short_never_partially_charges_the_next_group(self):
        first = self.add(1, "A")
        source = self.add(2, "B", source=True)
        target = self.add(4, "C")
        paid = self.replay(self.data.account(first, source, target), 3 * LEASE - 1)["budget"]
        self.assertEqual(paid["stop"], "insufficient_budget")
        self.assertEqual(paid["first_excluded"], target)
        self.assertEqual(paid["targets"], 1)
        self.assertEqual(paid["charged_card_ns"], {first: LEASE})
        self.assertEqual(paid["history_card_ns"], {})
        self.assertEqual(paid["history_first_used_by"], {})
        self.assertEqual(paid["history_spent_card_ns"], 0)
        self.assertEqual(paid["target_spent_card_ns"], LEASE)
        self.assertEqual(paid["shortfall_card_ns"], 1)
        self.assertEqual(paid["spent_card_ns"], LEASE)

    def test_mixed_arms_keep_their_windows_and_avoid_charging_stale_review_twice(self):
        source = self.add(1, "A", source=True, mixed=True)
        target = self.add(3, "T", mixed=True, bad=True)
        bundle = self.data.account(target, source)
        options = dict(before="2026-11-13", cases=list(self.data.cases.values()))
        original = self.data.report(**options)
        report = self.data.report(**options, accounting=bundle, budget_card_ns=2 * LEASE)
        self.assertEqual(original["strategies"], report["strategies"])
        self.assertEqual(original["trials"][0]["predictions"], report["trials"][0]["predictions"])
        self.assertAlmostEqual(report["history_only"][source]["cost"]["window_card_seconds"], 3.12)
        budget = report["budget"]
        self.assertEqual(budget["spent_card_ns"], 2 * LEASE)
        self.assertEqual(budget["strategies"]["calibrated"]["negative_transfer_card_ns"], LEASE)
        self.assertNotIn("events", json.dumps(report))
        # A re-signed reuse of the very same lease across the two roles must fail.
        src, dst = bundle["entries"][1], bundle["entries"][0]
        dst["reservation"]["lease_sha256"] = src["reservation"]["lease_sha256"]
        bundle["reviews"][target]["sha256"] = fixture.digest(dst)
        with self.assertRaisesRegex(ValueError, "duplicate cost evidence"):
            self.data.report(**options, accounting=bundle)

    def test_expired_unrelated_hardware_is_not_a_billable_dependency(self):
        other = self.add(1, "Other", source=True, soc="other")
        target = self.add(3, "T")
        report = self.replay(self.data.account(target), LEASE)
        self.assertEqual(report["history_only"], {})
        self.assertEqual(report["budget"]["charged_card_ns"], {target: LEASE})
        with self.assertRaisesRegex(ValueError, "unknown or unreviewed"):
            self.replay(self.data.account(other, target), 2 * LEASE)

    def test_missing_or_unapproved_reservation_cannot_partially_charge_other_sources(self):
        source = self.add(1, "A", source=True)
        other = self.add(2, "B", source=True)
        target = self.add(3, "C")
        for change in (
            dict(state="retired"),
            dict(state="pending"),
            dict(reviewed_on="2026-11-13"),
        ):
            with self.subTest(change=change):
                account = self.data.account(other, source, target)
                account["reviews"][source].update(change)
                paid = self.replay(account, 3 * LEASE)["budget"]
                self.assertEqual(paid["stop"], "unpaid_history")
                self.assertEqual(paid["unpaid_history_ids"], [source])
                self.assertEqual(paid["spent_card_ns"], 0)
                self.assertEqual(paid["charged_card_ns"], {})
        missing = self.replay(self.data.account(source, other), 3 * LEASE)["budget"]
        self.assertEqual(missing["stop"], "missing_reviewed_reservation")
        self.assertEqual(missing["spent_card_ns"], 0)
        tampered = self.data.account(source, other, target)
        tampered["entries"][0]["reservation"]["events"][2]["ns"] += 1
        with self.assertRaisesRegex(ValueError, "changed accounting record"):
            self.replay(tampered, 3 * LEASE)


if __name__ == "__main__":
    unittest.main()
