"""Cost sensitivity on temporary service-shaped records, never hardware evidence."""

import json
import unittest

import switch_holdout_cases as fixtures


SECOND = 10**9


class TransferCostRisk(unittest.TestCase):
    def setUp(self):
        self.f = fixtures.JointHoldout()
        self.addCleanup(self.f.doCleanups)
        self.f.setUp()

    def add(self, day, model, **kwargs):
        return self.f.add(day, model, implementation="active", **kwargs)

    def test_equal_counts_and_attempt_time_different_cost_risk(self):
        a = self.add(1, "A")
        b = self.add(2, "B")
        c = self.add(3, "C", bad=True)
        reports = []
        for durations, share in (((5, 9, 1), 0.1), ((5, 1, 9), 0.9)):
            data = self.f.account(a, b, c)
            for entry, duration in zip(data["entries"], durations):
                events = entry["reservation"]["events"]
                events[2]["ns"] = events[1]["ns"] + duration * SECOND
                events[3]["ns"] = events[2]["ns"] + SECOND
                data["reviews"][entry["experiment_id"]]["sha256"] = fixtures.digest(entry)
            report = self.f.report(accounting=data, budget_card_ns=60 * SECOND)
            reports.append(report)
            for key in ("nearest", "calibrated"):
                scored = report["budget"]["strategies"][key]
                self.assertEqual(scored["negative_transfer_rate"], 0.5)
                self.assertEqual(scored["attempt_card_ns"], 40 * SECOND)
                self.assertEqual(scored["negative_transfer_cost_share"], share)
                self.assertEqual(scored["unmatched_card_ns"], 4 * durations[-1] * SECOND)
                self.assertEqual(scored["no_net_gain_card_ns"], 0)
                self.assertEqual(set(scored["paired_targets"]), {b})
        # Replacing costs must not affect who was tried, predicted values or accuracy.
        self.assertEqual(reports[0]["strategies"], reports[1]["strategies"])
        for left, right in zip(*(report["trials"] for report in reports)):
            self.assertEqual(
                {k: v for k, v in left.items() if k != "cost"},
                {k: v for k, v in right.items() if k != "cost"},
            )

    def test_global_mae_can_reverse_the_same_target_comparison(self):
        a = self.add(1, "A", ms=80)
        b = self.add(2, "B", ms=112)
        report = self.f.report(accounting=self.f.account(a, b), budget_card_ns=40 * SECOND)
        results = report["budget"]["strategies"]
        nearest = results["nearest"]
        self.assertLess(nearest["mae"], results["zero"]["mae"])
        self.assertEqual(set(nearest["paired_targets"]), {b})
        self.assertAlmostEqual(nearest["paired_targets"][b]["gain_vs_frozen_control"], 3 / 7)
        self.assertAlmostEqual(nearest["paired_mae_delta_vs_zero"], 1 / 7)
        self.assertIsNone(results["zero"]["paired_mae_delta_vs_zero"])
        self.assertIsNone(results["zero"]["negative_transfer_cost_share"])

    def test_positive_tie_zero_loss_and_above_threshold_veto(self):
        a = self.add(1, "A", ms=80)
        # Same-day targets cannot veto or train one another.
        tie = self.add(2, "B", ms=128)
        zero = self.add(2, "C", ms=160)
        loss = self.add(2, "D", ms=200)
        veto = self.add(2, "E")
        f = self.f.f
        path = f.dest / (veto + ".yaml")
        path.write_text(
            path.read_text(encoding="utf-8").replace("decision: accepted", "decision: rejected"),
            encoding="utf-8",
        )
        ledger = json.loads(f.ledger.read_text())
        ledger[veto]["sha256"] = fixtures.memory.lessons.digest(path)
        f.ledger.write_text(json.dumps(ledger))
        data = self.f.account(a, tie, zero, loss, veto)
        # Distinct reservations on the same day.
        for i, entry in enumerate(data["entries"]):
            for event in entry["reservation"]["events"]:
                event["ns"] += i * 10 * SECOND
            data["reviews"][entry["experiment_id"]]["sha256"] = fixtures.digest(entry)
        report = self.f.report(accounting=data, budget_card_ns=100 * SECOND, cost=0.25)
        for key in ("nearest", "calibrated"):
            result = report["budget"]["strategies"][key]
            self.assertEqual(result["negative_transfer_card_ns"], 80 * SECOND)
            self.assertEqual(result["no_net_gain_card_ns"], 60 * SECOND)
            self.assertEqual(result["no_net_gain_cost_share"], 0.75)
            self.assertEqual(result["nonpositive_gain_cost_share"], 0.5)
            self.assertEqual(result["rejected_above_threshold_cost_share"], 0.25)
            self.assertEqual(result["unmatched_cost_share"], 0)
            self.assertEqual(set(result["paired_targets"]), {tie, zero, loss, veto})

    def test_pending_or_unaffordable_label_not_in_pairs_or_costs(self):
        a = self.add(1, "A")
        b = self.add(2, "B", bad=True)
        c = self.add(3, "C")
        data = self.f.account(a, b, c)
        for pending in (False, True):
            if pending:
                data["reviews"][b]["state"] = "pending"
            report = self.f.report(
                accounting=data, budget_card_ns=60 * SECOND if pending else 40 * SECOND - 1
            )
            self.assertEqual(report["budget"]["first_excluded"], b)
            for result in report["budget"]["strategies"].values():
                self.assertIsNone(result["negative_transfer_cost_share"])
                self.assertIsNone(result["paired_mae_delta_vs_zero"])
                self.assertEqual(result["paired_targets"], {})
                self.assertEqual(result["attempt_card_ns"], 0)
        self.assertEqual(report["budget"]["stop"], "missing_reviewed_reservation")


if __name__ == "__main__":
    unittest.main()
