"""Paired phase transfer using ordered scheduler windows, independent of warmups."""

from copy import deepcopy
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


def split_run(*, lengths=(10, 30, 5), drafts=2, commits=1):
    """The mixed step contains a first output and a separate decode decision."""
    a, b, c = lengths
    work = (
        (1, 1 + a, [[0, 2, 0, 1], [1, 2, 0, 0]]),
        (1 + a, 1 + a + b, [[0, 0, drafts, commits], [1, 1, 0, 1]]),
        (1 + a + b, 1 + a + b + c, [[1, 0, 0, 1]]),
    )
    rank = dict(
        rank=0,
        replica=0,
        stage=0,
        lane=0,
        steps=[dict(start_ns=x, end_ns=y, slots=z) for x, y, z in work],
    )
    group = dict(
        start_ns=1,
        requests=[dict(end_ns=1 + a + b), dict(end_ns=1 + a + b + c)],
        execution=dict(ranks=[rank]),
    )
    return dict(measured_ns=a + b + c, groups=1, execution_timing=timing.analyze(group))


def legacy(data):
    old = deepcopy(data)
    for r in old["runs"]:
        t = r["execution_timing"]
        t["schema"] = "switch-rewrite-timing/v1"
        for row in t["phases"].values():
            for name in (
                "first_output_tokens",
                "decode_committed_tokens",
                "decode_scheduled_tokens",
                "continued_prefill_tokens",
            ):
                del row[name]
    return old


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

    def test_mixed_chunk_and_uncommitted_drafts_refine_only_the_review(self):
        baseline = dict(runs=[split_run(drafts=0) for _ in range(3)])
        candidate = dict(runs=[split_run(), split_run(), split_run(drafts=0)])
        out = feedback.compare(baseline, candidate, matched_outputs=True, primary=True)
        hint = out["reprofile"]
        self.assertEqual(hint["observe"], "mixed")
        self.assertEqual(hint["review_axes"][:2], ["prefill_chunk", "mtp"])
        self.assertEqual(hint["scheduler_review"]["continued_prefill_rounds"], 3)
        self.assertEqual(hint["scheduler_review"]["uncommitted_draft_rounds"], 2)
        self.assertEqual(out["median_delta_ns"], 0)
        self.assertFalse(out["automatic_change"] or out["causal_claim"])
        old = feedback.compare(
            legacy(baseline), legacy(candidate), matched_outputs=True, primary=True
        )
        self.assertEqual(old["pairs"], out["pairs"])
        self.assertEqual(
            old["reprofile"]["review_axes"], ["max_num_batched_tokens", "max_num_seqs"]
        )
        self.assertNotIn("scheduler_review", old["reprofile"])
        for matched, primary in ((False, True), (True, False)):
            self.assertIsNone(
                feedback.compare(baseline, candidate, matched_outputs=matched, primary=primary)[
                    "reprofile"
                ]
            )

    def test_require_same_round_majority_not_warmup_control_or_another_phase(self):
        fast = split_run(drafts=0)
        # Two rounds have unused drafts, but only one has them in a dominant mixed step.
        other = split_run(lengths=(10, 5, 30))
        candidate = dict(runs=[split_run(), fast, other], warmups=[split_run()] * 10)
        control = dict(runs=[split_run() for _ in range(3)])
        hint = feedback.compare(control, candidate, matched_outputs=True, primary=True)["reprofile"]
        self.assertEqual(hint["review_axes"][0], "prefill_chunk")
        self.assertNotIn("mtp", hint["review_axes"])
        self.assertEqual(hint["scheduler_review"]["uncommitted_draft_rounds"], 1)
        candidate = dict(runs=[split_run(commits=3) for _ in range(3)])
        hint = feedback.compare(candidate, candidate, matched_outputs=True, primary=True)[
            "reprofile"
        ]
        self.assertNotIn("mtp", hint["review_axes"])
        half = dict(runs=[split_run(drafts=n) for n in (0, 0, 2, 2)])
        hint = feedback.compare(half, half, matched_outputs=True, primary=True)["reprofile"]
        self.assertNotIn("mtp", hint["review_axes"])

    def test_pure_prefill_continuation_and_decode_regression(self):
        def chunked(drafts, decode):
            r = run(40, decode, 1)
            steps = [
                dict(start_ns=1, end_ns=21, slots=[[0, 2, 0, 0]]),
                dict(start_ns=21, end_ns=41, slots=[[0, 2, 0, 1]]),
                dict(start_ns=41, end_ns=41 + decode, slots=[[0, 0, drafts, 1]]),
            ]
            rank = dict(rank=0, replica=0, stage=0, lane=0, steps=steps)
            group = dict(
                start_ns=1, requests=[dict(end_ns=42 + decode)], execution=dict(ranks=[rank])
            )
            r["execution_timing"] = timing.analyze(group)
            return r

        base = dict(runs=[chunked(0, 5) for _ in range(3)])
        hint = feedback.compare(base, base, matched_outputs=True, primary=True)["reprofile"]
        self.assertEqual(hint["review_axes"][0], "prefill_chunk")
        self.assertEqual(hint["scheduler_review"]["continued_prefill_rounds"], 3)
        changed = dict(runs=[chunked(2, 12) for _ in range(3)])
        hint = feedback.compare(base, changed, matched_outputs=True, primary=True)["reprofile"]
        self.assertEqual(hint["observe"], "decode")
        self.assertEqual(hint["review_axes"][0], "mtp")
        self.assertEqual(hint["reason"], "increased_wall_time")

    def test_incomplete_pairs_clocks_counters_and_mixed_versions_are_rejected(self):
        def invalid(candidate):
            with self.assertRaises(ValueError):
                feedback.compare(self.base, candidate, matched_outputs=True, primary=True)

        invalid(legacy(self.base))
        invalid(dict(runs=self.base["runs"][:-1]))
        for key, value in (
            ("schema", "other"),
            ("groups", 2),
            ("traced_groups", True),
            ("traced_wall_ns", 1),
            ("active_union_ns", 0),
            ("tp_solo_tail_ns", -1),
        ):
            changed = deepcopy(self.base)
            changed["runs"][1]["execution_timing"][key] = value
            invalid(changed)
        missing = deepcopy(self.base)
        missing["runs"][0]["execution_timing"] = None
        invalid(missing)
        malformed = deepcopy(self.base)
        del malformed["runs"][2]["execution_timing"]["phases"]["mixed"]["decode_scheduled_tokens"]
        invalid(malformed)
        different = deepcopy(self.base)
        different["runs"][1]["groups"] = 2
        different["runs"][1]["execution_timing"].update(groups=2, traced_groups=2)
        invalid(different)
