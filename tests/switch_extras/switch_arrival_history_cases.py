"""Cohort arithmetic over synthetic overlapping intervals and optional archived summaries."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import switch_apc_history_cases as fixtures

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_arrival_history as history


def panel(*values):
    stage, diagnostic = fixtures.fixture()
    cohorts = diagnostic["analysis"]["pairs"][0]["arms"]["candidate"]["cohorts"]
    for row, value in zip(cohorts, values):
        row["mean_ttft_ms"] = value
    stage["pairs"][0]["hot"]["candidate"]["mean_ttft_ms"] = (
        2 * values[0] + 2 * values[1] + values[2]
    ) / 5
    return history.apc._summarize(stage, diagnostic)["pairs"][:1]


class ArrivalHistory(unittest.TestCase):
    def test_submit_counts_not_equal_weights_or_elapsed_intervals(self):
        data = history._panel(panel(50, 210, 520))
        self.assertEqual([x["contribution_ms"] for x in data["cohorts"]], [-20, 4, 4])
        self.assertEqual(data["overall_delta_ms"], -12)
        self.assertEqual(data["later24_contribution_ms"], 8)
        self.assertEqual(data["offset_status"], "partial")
        self.assertAlmostEqual(data["offset_fraction"], 0.4)

    def test_full_offset_reversal_and_no_first_group_saving(self):
        for values, status, ratio in (
            ((80, 200, 540), "full", 1.0),
            ((80, 200, 550), "reversed", 1.25),
            ((50, 190, 500), "none", 0.0),
            ((100, 200, 540), "no_first16_saving", None),
        ):
            with self.subTest(values=values):
                result = history._panel(panel(*values))
                self.assertEqual(result["offset_status"], status)
                self.assertEqual(result["offset_fraction"], ratio)

    def test_rounding_is_tolerated_but_common_arm_drift_does_not_cancel(self):
        pairs = panel(50, 210, 520)
        pairs[0]["candidate"]["mean_ttft_ms"] += 1e-11
        data = history._panel(pairs)
        self.assertLessEqual(abs(data["closure_error_ms"]), data["closure_tolerance_ms"])
        for arm in history.apc.ARMS:
            pairs[0][arm]["mean_ttft_ms"] += 0.01
        with self.assertRaises(ValueError):
            history._panel(pairs)

    def test_missing_source_has_no_fallback_to_fixtures(self):
        with patch.object(history.apc, "audit", side_effect=history.apc.HistoryUnavailable):
            with self.assertRaises(history.apc.HistoryUnavailable):
                history.audit()

    def test_three_local_pairs_when_available(self):
        try:
            result = history.audit()
        except history.apc.HistoryUnavailable as exc:
            self.skipTest(str(exc))
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertEqual(result["status"], "needs_request_clocks")
        for key in ("p95_recomputed", "queue_inferred", "causal_attribution", "admission_granted"):
            self.assertFalse(result[key])
        pairs = result["pairs"]
        self.assertEqual([p["pair"] for p in pairs], [0, 1, 2])
        self.assertEqual([p["offset_status"] for p in pairs], ["partial", "none", "none"])
        self.assertAlmostEqual(pairs[0]["offset_fraction"], 0.8162706699609574)
        self.assertAlmostEqual(pairs[0]["overall_delta_ms"], -1674.659385951236)
        self.assertAlmostEqual(result["all_pairs"]["overall_delta_ms"], -9301.777675421908)
        self.assertEqual([c["count"] for c in result["all_pairs"]["cohorts"]], [48, 48, 24])
        for p in pairs + [result["all_pairs"]]:
            self.assertLessEqual(abs(p["closure_error_ms"]), p["closure_tolerance_ms"])
