"""Paired phase transfer using ordered scheduler windows, independent of warmups."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_rewrite_timing as timing
    import switch_rewrite_feedback as feedback


def run(prefill, decode, gap):
    steps = [
        dict(start_ns=1, end_ns=1 + prefill, slots=[[0, 4, 0, 1]]),
        dict(start_ns=1 + prefill, end_ns=1 + prefill + decode, slots=[[0, 0, 0, 1]]),
    ]
    rank = dict(rank=0, replica=0, stage=0, lane=0, steps=steps)
    total = prefill + decode + gap
    t = timing.analyze(
        dict(start_ns=1, requests=[dict(end_ns=1 + total)], execution=dict(ranks=[rank]))
    )
    return dict(measured_ns=total, groups=1, execution_timing=t)


def arm(*runs):
    return dict(warmups=[run(5000, 1000, 1)], runs=[run(*s) for s in runs])


class PhaseFeedback(unittest.TestCase):
    def setUp(self):
        self.base = arm(*([(80, 10, 10)] * 3))

    def test_receipt_pair_preserves_negative_outlier_and_identifies_shift(self):
        candidate = arm((10, 50, 5), (11, 50, 6), (90, 15, 23))
        out = feedback.compare(self.base, candidate, matched_outputs=True, primary=True)
        self.assertEqual(out["median_delta_ns"], -33)
        self.assertEqual(out["pairs"][-1]["delta_ns"], 28)
        self.assertTrue(out["dominant_changed"])
        self.assertEqual(out["reprofile"]["observe"], "decode")
        self.assertEqual(out["reprofile"]["reason"], "remaining_exposure")
        for pair in out["pairs"]:
            self.assertIsNone(pair["solo_tp_tail_delta_ns"])
            self.assertEqual(sum(pair["parts_delta_ns"].values()), pair["delta_ns"])

    def test_regression_follows_growing_gap_instead_of_largest_phase(self):
        candidate = arm(*([(78, 9, 38)] * 3))
        out = feedback.compare(self.base, candidate, matched_outputs=True, primary=True)
        self.assertFalse(out["dominant_changed"])
        self.assertEqual(out["candidate_dominant"], "prefill")
        self.assertEqual(out["reprofile"]["observe"], "dispatch_and_drain")
        self.assertFalse(out["automatic_change"] or out["causal_claim"])

    def test_ties_invalid_outputs_padding_and_cross_generation_abstain(self):
        tied = arm(*([(40, 40, 9)] * 3))
        for matched, primary, other in (
            (True, True, tied),
            (False, True, self.base),
            (True, False, self.base),
        ):
            out = feedback.compare(self.base, other, matched_outputs=matched, primary=primary)
            self.assertIsNone(out["reprofile"])
        self.base["runs"][0]["measured_ns"] += 1
        with self.assertRaisesRegex(ValueError, "partial rank clock"):
            feedback.compare(self.base, tied, matched_outputs=True, primary=True)
