"""Bounds on the optional choice of the next diagnostic comparison."""

from pathlib import Path
import math
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_arrival_guidance as guide
    from switch_planner import EFFICIENCY


class Quote:
    def fits(self, first, second):
        return first["price"] + second["price"] <= 10


class GuidedDesign(unittest.TestCase):
    def compare(
        self,
        *,
        score=0.5,
        alternate=0.499,
        metric="two",
        axes=("graph",),
        candidates=None,
        budget=None,
        bound=0,
    ):
        prior = dict(graph=0, gdn=1)
        if candidates is None:
            candidates = [dict(graph=1, gdn=0), dict(graph=1, gdn=1)]
        rows = [
            dict(
                candidate=str(i),
                settings=cfg,
                price=8 if i else 5,
                bound=0 if i else bound,
                **({metric: alternate if i else score} if metric else {}),
            )
            for i, cfg in enumerate(candidates)
        ]
        if budget:
            rows.append(dict(rows[0], candidate="cheap", settings=dict(graph=0, gdn=0), price=5))

        def cold(item):
            return item["bound"] > 0, item["bound"]

        ranked, summary = guide.prioritize(
            rows, prior, dict(axes=list(axes)), metric or "profile_seed", metric, 2, budget, cold
        )
        self.assertEqual(summary["selected"], ranked[0]["candidate"])
        self.assertEqual({r["candidate"] for r in rows}, {r["candidate"] for r in ranked})
        if metric and metric != "continuation_value":
            self.assertEqual(ranked[0][guide.SCORE], max(r[guide.SCORE] for r in ranked))
            self.assertTrue(all(guide.SCORE not in r for r in rows))
            for r in ranked:
                self.assertEqual(
                    r[metric], rows[int(r["candidate"]) if r["candidate"] != "cheap" else 0][metric]
                )
        return summary

    def test_inclusive_one_percent_limit_applies_to_the_actual_objective(self):
        for metric in ("one", "two", EFFICIENCY):
            with self.subTest(metric=metric):
                equal = self.compare(metric=metric, alternate=0.495)
                self.assertEqual(equal["status"], "prioritized")
                self.assertAlmostEqual(equal["relative_loss"], 0.01)
                lost = self.compare(metric=metric, alternate=math.nextafter(0.495, 0))
                self.assertEqual(lost["status"], "outside_tolerance")
                self.assertEqual(lost["selected"], "0")
                self.assertEqual(
                    self.compare(metric=metric, score=0, alternate=0)["status"], "no_positive_score"
                )

    def test_preserves_continuation_successor_and_reviewed_prior(self):
        for k, expected in [
            (dict(metric="continuation_value"), "preserve_continuation"),
            (dict(budget=Quote()), "preserve_affordable_successor"),
            (dict(metric=None, bound=0.01), "preserve_reviewed_prior"),
            (dict(metric=None, budget=Quote()), "preserve_affordable_successor"),
            (dict(axes=[]), "inconclusive"),
        ]:
            with self.subTest(expected=expected):
                decision = self.compare(**k)
                self.assertEqual(decision["status"], expected)
                self.assertEqual(decision["selected"], "0")
        self.assertEqual(self.compare(metric=None)["status"], "prioritized")

    def test_never_treats_other_changes_as_isolated(self):
        for cfg in [
            dict(graph=1, gdn=0),
            dict(graph=1, gdn=1, operator_sha256="b" * 64),
            dict(graph=0, gdn=0),
        ]:
            s = self.compare(candidates=[cfg])
            self.assertEqual(s["status"], "no_isolated_candidate")
        self.assertFalse(guide.isolated(dict(tp=4, dp=1), dict(tp=2, dp=2), ["tp", "dp", "pp"]))

    def test_preserves_single_axis_beyond_returned_top_twelve(self):
        prior = dict(graph=0, gdn=1)
        cfgs = [dict(prior, graph=1, width=k) for k in range(12)] + [dict(prior, graph=1)]
        s = self.compare(candidates=cfgs)
        self.assertEqual(s["original_rank"], 13)
        self.assertEqual(s["changes_from_profiled"], ["graph"])
        for axis in ["tp", "max_num_batched_tokens", "max_num_seqs", "prefill_chunk"]:
            s = self.compare(axes=[axis], candidates=cfgs[:1] + [dict(prior, **{axis: 2})])
            self.assertEqual(s["changes_from_profiled"], [axis])
