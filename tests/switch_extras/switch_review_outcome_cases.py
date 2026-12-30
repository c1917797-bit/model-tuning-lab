"""What the same frozen recommendation costs on alternative synthetic target outcomes."""

import unittest

import switch_transfer_comparison_cases as comparison

SECOND = comparison.SECOND


class ReviewOutcome(unittest.TestCase):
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
