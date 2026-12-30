"""Pinned row schedule, synthetic first-token clocks and unchanged completion times."""

import unittest

from switch_query_rewrite_cases import flow
from switch_rewrite_metrics_cases import metrics, receipt_for, sample_plan


def latency_tail(receipt, *, high=(0, 16, 16, 17), reverse=False):
    """Vary only first_ns. Leave all group starts, outputs, last_ns and end_ns intact."""
    for batch in receipt["batches"]:
        for count, pair in zip(high, batch["rounds"]):
            for arm in pair:
                varying = (arm["name"] == "new_optimized") != reverse
                index = 0
                for group in arm["groups"]:
                    for response in group["requests"]:
                        first = 2_000_000 if reverse else 2_100_000
                        if varying:
                            first = 2_190_000 if index < count else 2_000_000
                        response["first_ns"] = group["start_ns"] + first
                        index += 1


class PooledLatency(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = flow.plan(sample_plan()["arms"], scope="fixture")

    def test_pooled_ttft_rejects_all_widths_despite_faster_medians_and_throughput(self):
        main = receipt_for(self.plan)
        latency_tail(main)
        report = metrics.verify(self.plan, main)
        self.assertEqual([r["batch"] for r in report["batches"]], [1, 5, 8, 16])
        for row in report["batches"]:
            self.assertLess(row["candidate_over_control"]["ttft_p95_ms"], 1)
            self.assertAlmostEqual(row["pooled"]["requests_per_s"]["pooled_ratio"], 2)
            for arm in row["arms"].values():
                self.assertLess(max(arm["max_over_min"].values()), 1.10)
        self.assertFalse(report["front_gate"])
        for row in report["batches"]:
            # 49 of 960 are slow, so the 912th ordered value is 2.19 ms.
            self.assertEqual(row["reasons"], ["pooled_regression.ttft_p95_ms"])
            panel = row["pooled_latency"]["ttft_p95_ms"]
            self.assertAlmostEqual(panel["control"], 2.1)
            self.assertAlmostEqual(panel["treatment"], 2.19)
            self.assertAlmostEqual(panel["pooled_ratio"], 2.19 / 2.1)
        with self.assertRaisesRegex(ValueError, "front gate"):
            metrics.check_stage(self.plan, "old_best", prior=main)

    def test_slow_control_is_not_a_candidate_regression(self):
        main = receipt_for(self.plan)
        latency_tail(main, reverse=True)
        report = metrics.verify(self.plan, main)
        self.assertTrue(report["front_gate"])
        for row in report["batches"]:
            panel = row["pooled_latency"]["ttft_p95_ms"]
            self.assertAlmostEqual(panel["pooled_ratio"], 2 / 2.19)

    def test_only_48_slow_requests_and_an_entire_slow_warmup_are_below_the_cutoff(self):
        main = receipt_for(self.plan)
        latency_tail(main, high=(320, 16, 16, 16))
        report = metrics.verify(self.plan, main)
        self.assertTrue(report["front_gate"])
        for row in report["batches"]:
            self.assertAlmostEqual(row["pooled_latency"]["ttft_p95_ms"]["treatment"], 2)

    def test_cross_tokenizer_preserves_ttft_but_not_tpot(self):
        prior = receipt_for(self.plan)
        main = receipt_for(self.plan, control="old_best", prior=prior)
        latency_tail(main)
        report = metrics.verify(self.plan, main, prior=prior)
        for row in report["batches"]:
            self.assertFalse(row["same_tokenizer"])
            self.assertEqual(row["reasons"], ["pooled_regression.ttft_p95_ms"])
            self.assertIsNone(row["pooled_latency"]["tpot_p95_ms"])
            self.assertAlmostEqual(row["pooled_latency"]["ttft_p95_ms"]["control"], 2.1)

    def test_all_tail_widths_remain_coverage_only_even_without_padding(self):
        main = receipt_for(self.plan)
        tail = receipt_for(self.plan, section="coverage")
        latency_tail(tail, high=(0, 1, 1, 7))
        report = metrics.verify_coverage(self.plan, main, tail)
        self.assertEqual(report["covered_requests"], 357)
        for row in report["batches"]:
            self.assertEqual(row["reasons"], [])
            self.assertIsNone(row["pooled_latency"])
