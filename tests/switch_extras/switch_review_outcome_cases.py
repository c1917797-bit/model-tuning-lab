"""What the same frozen recommendation costs on alternative synthetic target outcomes."""

import json
import unittest

import switch_transfer_comparison_cases as comparison
import switch_transfer_slices_cases as groups

SECOND = comparison.SECOND


class ReviewOutcome(unittest.TestCase):
    def test_expensive_regression_is_not_diluted_by_shared_attempts(self):
        rows = [groups._trial(i, "A", 0.4) for i in range(10)] + [groups._trial(10, "B", -0.1)]
        charged = {}
        for i, row in enumerate(rows):
            row.update(
                cost=dict(onboarding_hours=None),
                held_sources={"private-source": "source_review"} if i in (0, 10) else {},
            )
            row["context"].update(
                checkpoint_sha256=groups.digest(row["context"]["model"]),
                workloads_sha256=groups.digest("long" if i == 10 else "short"),
            )
            charged[row["id"]] = SECOND * (100 if i == 10 else 1)
        total = groups.holdout._review_comparison(rows, charged=charged)
        self.assertAlmostEqual(total["grouped"]["negative_transfer_rate"], 1 / 11)
        self.assertAlmostEqual(total["grouped"]["negative_transfer_cost_share"], 100 / 110)
        self.assertEqual(total["added"]["negative_transfer_rate"], 0.5)
        self.assertAlmostEqual(total["added"]["negative_transfer_cost_share"], 100 / 101)
        self.assertAlmostEqual(total["added"]["coverage"], 2 / 11)
        self.assertAlmostEqual(total["shared"]["coverage"], 9 / 11)
        self.assertEqual(total["added"]["abstained"], 9)
        report = groups.slices.summarize(rows, charged=charged)
        for axis in report["by"].values():
            self.assertEqual(sum(r["added"]["attempts"] for r in axis.values()), 2)
            self.assertEqual(
                sum(r["added"]["attempt_card_ns"] for r in axis.values()), 101 * SECOND
            )
            self.assertEqual(
                sum(r["added"]["negative_transfer_card_ns"] for r in axis.values()), 100 * SECOND
            )
        for axis, key in (
            ("model", "B"),
            ("checkpoint_sha256", groups.digest("B")),
            ("workloads_sha256", groups.digest("long")),
        ):
            tail = report["by"][axis][key]["added"]
            self.assertEqual(tail["coverage"], 1)
            self.assertEqual(tail["negative_transfer_rate"], 1)
            self.assertAlmostEqual(tail["paired_mae_delta_vs_zero"], 0.4)
        self.assertEqual(report["by"]["model"]["A"]["added"]["coverage"], 0.1)
        self.assertNotIn("private-", json.dumps(report))

    def test_added_attempts_need_separate_labels_and_budget(self):
        rows = [groups._trial(1, "A", None), groups._trial(2, "B", 0.5, abstain=True)]
        for row in rows:
            row["held_sources"] = {"private-source": "shared_checkpoint"}
        raw = groups.slices.summarize(rows)["by"]["model"]
        self.assertNotIn("attempt_card_ns", raw["A"]["added"])
        self.assertEqual(raw["A"]["added"]["negative_transfers"], 1)
        self.assertIsNone(raw["A"]["added"]["mae"])
        self.assertEqual(raw["B"]["added"]["coverage"], 0)
        self.assertIsNone(raw["B"]["added"]["negative_transfer_rate"])
        paid = groups.slices.summarize(rows, charged={r["id"]: SECOND for r in rows})["by"]["model"]
        self.assertEqual(paid["A"]["added"]["unmatched_card_ns"], SECOND)
        self.assertIsNone(paid["A"]["added"]["paired_mae_delta_vs_zero"])
        self.assertIsNone(paid["B"]["added"]["negative_transfer_cost_share"])

    def run_target(self, duration, *, bad=False):
        fixture = comparison.TransferComparison()
        fixture.setUp()
        try:
            fx = fixture.fx
            a = fixture.source(1, "S")
            b = fx.add(2, "First", payload="First")
            c = fixture.source(3, "U", kind="noisy")
            d = fx.add(4, "Last", ms=duration, bad=bad, payload="Last")
            report = fx.data.report(
                before="2026-11-13",
                accounting=fx.data.account(a, b, c, d),
                budget_card_ns=80 * SECOND,
                cost=0.05,
            )
            previous, trial = report["trials"]
            self.assertEqual(previous["train_ids"], [a])
            self.assertEqual(trial["train_ids"], [a, b])
            self.assertEqual(trial["held_sources"], {c: "source_review"})
            self.assertEqual(report["budget"]["spent_card_ns"], 80 * SECOND)
            results = report["budget"]["review_comparison"]
            self.assertEqual(results["shared"]["attempts"], 1)
            self.assertEqual(results["added"]["attempts"], 1)
            self.assertEqual(results["grouped"]["attempts"], 2)
            self.assertEqual(results["pooled"]["attempts"], 1)
            self.assertEqual(
                results["pooled"]["attempted_targets"], results["shared"]["attempted_targets"]
            )
            self.assertEqual(set(results["added"]["attempted_targets"]), {d})
            return trial, results
        finally:
            fixture.doCleanups()

    def test_outcome_changes_cost_and_error_but_cannot_change_forecast(self):
        frozen = None
        for duration, bad, bucket in (
            (100, False, "positive"),
            (155, False, "no_net_gain"),
            (160, False, "no_net_gain"),
            (200, False, "no_net_gain"),
            (110, True, "unmatched"),
        ):
            with self.subTest(ms=duration, bad=bad):
                row, results = self.run_target(duration, bad=bad)
                features = {
                    k: row[k]
                    for k in ("predictions", "attempts", "source_groups", "net_lower", "nearest_id")
                }
                if frozen is None:
                    frozen = features
                self.assertEqual(features, frozen)
                added = results["added"]
                self.assertEqual(added["attempted_targets"][row["id"]]["outcome"], bucket)
                loss = 0 if bucket == "positive" else 20 * SECOND
                self.assertEqual(added["negative_transfer_card_ns"], loss)
                self.assertEqual(results["grouped"]["negative_transfer_card_ns"], loss)
                self.assertEqual(results["pooled"]["negative_transfer_card_ns"], 0)
                if bad:
                    self.assertIsNone(added["mae"])
                    self.assertIsNone(added["paired_mae_delta_vs_zero"])
                else:
                    gain = 160 / duration - 1
                    error = abs(gain - row["predictions"]["calibrated"])
                    self.assertAlmostEqual(added["mae"], error)
                    self.assertAlmostEqual(added["paired_mae_delta_vs_zero"], error - abs(gain))
                    self.assertEqual(
                        added["nonpositive_gain_card_ns"], 20 * SECOND if duration >= 160 else 0
                    )


if __name__ == "__main__":
    unittest.main()
