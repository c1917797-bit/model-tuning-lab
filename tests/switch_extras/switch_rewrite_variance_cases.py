"""Synthetic encodings and clocks. No corpus, weights, hardware or real billing."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from switch_rewrite_abort_cases import example_failures
from switch_rewrite_budget_cases import receipts
from switch_rewrite_cost_cases import example_price, synthetic_plan
from switch_rewrite_usage_cases import example_ledger

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_rewrite_abort as abort
    import switch_rewrite_cost as cost
    import switch_rewrite_usage as usage
    from switch_rewrite_variance import audit


def cancelling_quote(plan):
    # One synthetic group lasts (batch + 4) units. Overprice 357 width-one
    # groups by exactly the deficit on 23 width-sixteen groups per stage.
    price = example_price(plan, prefill_tps=100_000, decode_tps=100_000, startup_ns=0, release_ns=0)
    for arm, rates in price["arms"].items():
        control = arm != "new_optimized"
        for rate in rates["batches"]:
            n = rate["batch"]
            bias = {1: 23, 16: -357}.get(n, 0) * 80_000 if control else 0
            rate["startup_ns"] = 25 if n == 1 and control else 0
            unit = 2_000_000 if control else 1_000_000
            rate["group_ns"] = (n + 4) * unit - n * (32 + 16) * 10_000 + bias
    return cost.estimate(plan, price)


class RewriteVariance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = synthetic_plan(new=32, old=32)
        cls.quote = cancelling_quote(cls.plan)
        cls.records = receipts(cls.plan)

    def test_exact_total_masks_both_width_and_tail_underestimates(self):
        used = usage.verify(self.plan, self.records, example_ledger(self.plan, self.records))
        out = audit(self.quote, used, None)
        self.assertEqual(out["paid_ns"], self.quote["total_ns"])
        self.assertEqual(out["paid_delta_ns"], 0)
        self.assertEqual(out["summary"]["underestimated_ns"], 21_020_160_960)
        self.assertEqual(out["summary"]["overestimated_ns"], 21_020_160_960)
        self.assertEqual(
            [b["summary"]["delta_ns"] for b in out["batches"]],
            [-21_020_160_960, 0, 0, 21_020_160_960],
        )
        self.assertEqual(
            [s["summary"]["delta_ns"] for s in out["steps"]], [-281_600_000, 281_600_000] * 2
        )
        for step in out["steps"]:
            for cell in step["batches"]:
                self.assertEqual(
                    sum(a["delta_ns"] for a in cell["arms"].values()), cell["delta_ns"]
                )
        self.assertNotIn("sha256", json.dumps(out, allow_nan=False))

    def test_padded_prefix_uses_each_arms_own_tokenizer_and_all_rounds(self):
        plan = synthetic_plan(new=32, old=[33] * 11 + [32] * 346)
        records = receipts(plan)
        used = usage.verify(plan, records, example_ledger(plan, records))
        out = audit(cancelling_quote(plan), used, None)
        arms = out["steps"][3]["batches"][3]["arms"]
        old, new = arms["old_best"], arms["new_optimized"]
        self.assertEqual(old["padding"], 4 * 11)
        self.assertEqual(new["input_tokens"], 4 * 48 * 32)
        self.assertEqual(old["input_tokens"], 4 * (37 * 32 + 11 * 33))
        self.assertEqual(new["group_delta_ns"], 0)
        expected = 4 * 4 * (3 * 28_560_000 - 11 * 10_000)
        self.assertEqual(old["group_underestimated_ns"], expected)
        self.assertEqual(old["group_overestimated_ns"], 0)
        self.assertEqual(old["group_delta_ns"], expected)

    def test_unmeasured_sections_and_failure_cost_are_separate(self):
        failures = example_failures(self.plan, [], None)
        empty = audit(self.quote, None, abort.verify(self.plan, [], None, failures))
        self.assertIsNone(empty["summary"])
        self.assertTrue(all(b["summary"] is None for b in empty["batches"]))
        self.assertEqual(empty["paid_delta_ns"], 400)
        prefix = self.records[:1]
        ledger = example_ledger(self.plan, prefix)
        ledger["leases"][0]["devices"] = 6
        used = usage.verify(self.plan, prefix, ledger)
        failures = example_failures(self.plan, prefix, ledger)
        failed = abort._verified(self.plan, prefix, ledger, failures, used)
        out = audit(self.quote, used, failed)
        self.assertEqual(out["completed_sections"], 1)
        self.assertEqual(out["summary"], out["steps"][0]["summary"])
        self.assertEqual(out["summary"]["spare_ns"], used["total_ns"] // 3)
        self.assertEqual(out["summary"]["idle_ns"], (30 + 40) * 4)
        self.assertEqual(out["failure_ns"], 400)
        self.assertEqual(out["paid_ns"], used["total_ns"] + 400)
        self.assertEqual(out["paid_delta_ns"], out["summary"]["delta_ns"] + 400)
        self.assertEqual([s["failure_ns"] for s in out["steps"]], [0, 400, 0, 0])
        for step in out["steps"][1:]:
            self.assertIsNone(step["summary"])
            self.assertIsNone(step["batches"])
        with self.assertRaisesRegex(ValueError, "plan mismatch"):
            audit(self.quote, dict(used, plan_sha256="changed"), failed)
