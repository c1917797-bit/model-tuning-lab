"""A small paired clock can pass with a noisy last step. Keep that risk visible."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from switch_prefill_timing_cases import fixture

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_prefill_audit as audit
    import switch_prefill_costs as costs
    import switch_prefill_followup as followup
    from switch_trial import digest


def sample(last):
    plan, workers = fixture()
    for clock in ("clock0", "clock1"):
        for r in workers[clock]["rows"]:
            start = r["stamps"][0]
            # Native repeat has a 15% slower last step. Total latency is unchanged.
            if r["arm"] == "repeat":
                r["stamps"] = [start, start + 885, start + 1000]
            elif r["arm"] == "patched":
                r["stamps"] = [start, start + 800 - last, start + 800]
    stub = dict(wall_ns=100, exclusive_ns=dict(projection=20, other=80), last=dict(wall_ns=10))
    with patch.object(costs, "validate", return_value=stub):
        return dict(report=audit.summarize(plan, workers))


class FollowUp(unittest.TestCase):
    def test_flag_at_fixed_limit_even_when_noise_hides_loss(self):
        for last, decision in (
            (104, "review_patch"),
            (105, "recheck_last_step"),
            (111, "recheck_last_step"),
        ):
            receipt = sample(last)
            prior = deepcopy(receipt)
            result = followup.summarize(receipt, digest(receipt))
            with self.subTest(last=last):
                self.assertEqual(receipt, prior)
                self.assertEqual(result["original_outcomes"]["review_patch"], 1)
                self.assertEqual(result["dispositions"], {decision: 1})
                pick = result["candidates"][0]
                self.assertEqual(pick["paired_last_floor"], 0.15)
                self.assertEqual(pick["last_losses"], 8)
                self.assertAlmostEqual(pick["last_drop"], 1 - last / 100)
                self.assertEqual(result["business_requests_credited"], 0)
                self.assertFalse(result["query_rewrite_measured"])
                self.assertFalse(result["deployment_permitted"])
                workload = result["required_workload"]
                self.assertEqual(workload["rows"], 357)
                self.assertEqual(
                    [r["batch"] for r in workload["fixed_batch_matrix"]], [1, 5, 8, 16]
                )
                for row in workload["fixed_batch_matrix"]:
                    for arm in ("new_native", "old_best"):
                        self.assertEqual(row[arm]["status"], "unmeasured")

    def test_reject_different_evidence_or_promoted_scope(self):
        receipt = sample(110)
        with self.assertRaisesRegex(ValueError, "timing receipt"):
            followup.summarize(receipt, "a" * 64)
        for key in (
            "default_enabled",
            "service_evidence",
            "deployment_permitted",
            "quality_accepted",
        ):
            edited = deepcopy(receipt)
            edited["report"][key] = True
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "synthetic"):
                followup.summarize(edited, digest(edited))
        receipt["report"]["choices"][0]["cuts"] = [16, 1]
        with self.assertRaisesRegex(ValueError, "different candidates"):
            followup.summarize(receipt, digest(receipt))
