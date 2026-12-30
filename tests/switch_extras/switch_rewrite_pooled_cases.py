"""Synthetic fixed-batch clocks with good medians but a slower combined run."""

import unittest

from switch_query_rewrite_cases import flow
from switch_rewrite_metrics_cases import metrics, receipt_for, sample_plan


def retime_last_width(receipt, candidate=(1080, 1080, 1177)):
    """Keep the original warmup and arm rotation. Only measured Batch 16 changes."""
    rounds = receipt["batches"][-1]["rounds"][1:]
    clock = rounds[0][0]["groups"][0]["start_ns"]
    for j, pair in enumerate(rounds):
        for arm in pair:
            units = candidate if arm["name"] == "new_optimized" else (1090, 1090, 1000)
            unit = units[j] * 1000
            for group in arm["groups"]:
                group["start_ns"] = clock
                for i, row in enumerate(group["requests"]):
                    row.update(
                        first_ns=clock + 2 * unit,
                        last_ns=clock + 4 * unit,
                        end_ns=clock + (5 + i) * unit,
                    )
                clock = group["requests"][-1]["end_ns"]


class PooledRewrite(unittest.TestCase):
    def setUp(self):
        self.plan = sample_plan(primary=320, extra=37)

    def test_pinned_input_and_full_report_keep_synthetic_cells_unmeasured(self):
        plan = flow.plan(sample_plan()["arms"], scope="fixture")
        self.assertEqual(len(plan["prompts"]), 357)
        front = receipt_for(plan)
        coverage = receipt_for(plan, section="coverage")
        for control in ("new_native", "old_best"):
            first = control == "new_native"
            args = dict(control=control, prior=None if first else front)
            main = receipt_for(plan, **args)
            tail = receipt_for(plan, section="coverage", **args)
            retime_last_width(main)
            previous = {} if first else dict(prior=front, prior_coverage=coverage)
            result = flow.report(plan, main, tail, **previous)
            self.check_reversal(result["primary"], same=first)
            self.assertFalse(result["ready_for_old_best"])
            for row in result["fixed_batch_matrix"]:
                for name in ("new_native", "old_best"):
                    self.assertEqual(row[name]["status"], "unmeasured")

    def check_reversal(self, report, *, same):
        self.assertTrue(all(not b["reasons"] for b in report["batches"][:-1]))
        row = report["batches"][-1]
        self.assertEqual(row["batch"], 16)
        self.assertTrue(
            all(v < 1.10 for arm in row["arms"].values() for v in arm["max_over_min"].values())
        )
        keys = ["requests_per_s", "tokens_per_s"] if same else ["requests_per_s"]
        clocks = ["ttft_p95_ms", "e2e_p95_ms"] + (["tpot_p95_ms"] if same else [])
        self.assertCountEqual(row["reasons"], ["pooled_regression." + key for key in keys + clocks])
        for key in clocks:
            data = row["pooled_latency"][key]
            self.assertLess(data["latency_margin"], 0)
            self.assertEqual(data["control_count"], 960)
            self.assertEqual(data["treatment_count"], 960)
            self.assertAlmostEqual(
                data["pooled_ratio"], 21.6 / 20.71 if key == "e2e_p95_ms" else 1177 / 1090
            )
        for key in keys:
            self.assertAlmostEqual(row["candidate_over_control"][key], 1090 / 1080)
            data = row["pooled"][key]
            # Equal request and token counts. Total times are 1.272 s vs 1.3348 s.
            self.assertAlmostEqual(data["pooled_ratio"], 3180 / 3337)
            self.assertEqual(len(data["ratios"]), 3)
            for actual, expected in zip(data["ratios"], (1090 / 1080, 1090 / 1080, 1000 / 1177)):
                self.assertAlmostEqual(actual, expected)

    def test_batch_16_blocks_front_and_cannot_unlock_old_best(self):
        rec = receipt_for(self.plan)
        retime_last_width(rec)
        report = metrics.verify(self.plan, rec)
        self.assertFalse(report["front_gate"])
        self.check_reversal(report, same=True)
        with self.assertRaisesRegex(ValueError, "front gate"):
            metrics.check_stage(self.plan, "old_best", prior=rec)

    def test_old_best_preserves_requests_and_only_compares_like_tokenizers(self):
        arms = self.plan["arms"]
        for same in (False, True):
            with self.subTest(same_tokenizer=same):
                if same:
                    arms["old_best"]["tokenizer_sha256"] = arms["new_native"]["tokenizer_sha256"]
                prior = receipt_for(self.plan)
                rec = receipt_for(self.plan, control="old_best", prior=prior)
                retime_last_width(rec)
                report = metrics.verify(self.plan, rec, prior=prior)
                self.check_reversal(report, same=same)
                if not same:
                    self.assertIsNone(report["batches"][-1]["pooled"]["tokens_per_s"])

    def test_existing_median_regression_is_not_counted_twice(self):
        rec = receipt_for(self.plan)
        retime_last_width(rec, (1200, 1200, 1200))
        row = metrics.verify(self.plan, rec)["batches"][-1]
        for key in ("requests_per_s", "tokens_per_s"):
            self.assertIn("regression." + key, row["reasons"])
            self.assertNotIn("pooled_regression." + key, row["reasons"])
            self.assertAlmostEqual(row["pooled"][key]["pooled_ratio"], 3180 / 3600)

    def test_supplement_remains_coverage_only_even_at_width_one_without_padding(self):
        main = receipt_for(self.plan)
        tail = receipt_for(self.plan, section="coverage")
        retime_last_width(tail)
        report = metrics.verify_coverage(self.plan, main, tail)
        self.assertEqual(report["covered_requests"], 357)
        for row in report["batches"]:
            self.assertEqual(row["reasons"], [])
            self.assertIsNone(row["pooled"])
