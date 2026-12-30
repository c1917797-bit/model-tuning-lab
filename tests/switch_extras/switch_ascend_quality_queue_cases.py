"""Paired whole-suite admission, using local tokenizers and deterministic cost examples."""

from copy import deepcopy
import sys
import unittest
from unittest.mock import patch

import switch_ascend_context_cases as fx

with patch.object(sys, "path", [str(fx.fx.ROOT / "scripts"), *sys.path]):
    import switch_ascend_quality_queue as queue


def choose(report, **options):
    return queue.select(report, **dict(dict(wall_ns=10**14, card_ns=10**14), **options))


class QualityQueue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(fx.Context.doClassCleanups)
        fx.Context.setUpClass()
        cls.fixture = fx.Context()
        cls.report = cls.fixture.report()

    def test_real_context_subset_and_per_arm_lifecycle(self):
        report = deepcopy(self.report)
        for devices, arm in enumerate(report["arms"].values(), 1):
            arm["devices"] = devices
        pin = fx.digest(report)
        result = choose(report)
        self.assertEqual(result["preflight_sha256"], pin)
        self.assertEqual(fx.digest(report), pin)
        self.assertEqual(result["coverage"], 2)
        self.assertEqual(result["next_dataset"], "gsm8k")
        self.assertEqual(
            result["pending"],
            dict(mmlu=["missing_dataset"], humaneval=["missing_sandbox"], longbenchv2=["queued"]),
        )
        self.assertFalse(result["device_requested"] or result["public_quality_pass"])
        second = choose(report, completed=["gsm8k"])
        self.assertEqual(second["next_dataset"], "longbenchv2")
        for ds, row in (("gsm8k", result), ("longbenchv2", second)):
            wall = cards = 0
            for arm in report["arms"].values():
                ns = arm["rates"]["startup_ns"] + 3 * arm["datasets"][ds]["round_ns"]
                ns += arm["rates"]["release_ns"]
                wall += ns
                cards += ns * arm["devices"]
            self.assertEqual((row["estimated_wall_ns"], row["estimated_card_ns"]), (wall, cards))
        overhead = sum(
            a["rates"]["startup_ns"] + a["rates"]["release_ns"] for a in report["arms"].values()
        )
        self.assertEqual(
            result["estimated_wall_ns"] + second["estimated_wall_ns"],
            report["estimated_wall_ns"] + overhead,
        )

    def test_exclude_one_complete_suite_at_a_time(self):
        for update, expected in (
            (dict(over_model_limit=1), "context"),
            (dict(prefill_over_budget=1), "prefill_over_budget"),
            (dict(errors=["lossy_input"]), "lossy_input"),
            (dict(rounds=2), "incomplete_suite"),
            (dict(segments=[]), "incomplete_suite"),
            (dict(estimated_wall_ns=1), "inconsistent_price"),
            (dict(reasons=["hbm"]), "hbm"),
        ):
            with self.subTest(update=update):
                report = deepcopy(self.report)
                report["arms"]["old_best"]["datasets"]["gsm8k"].update(update)
                report.update(status="capacity_exceeded", feasible=False)
                result = choose(report)
                self.assertEqual(result["next_dataset"], "longbenchv2")
                self.assertIn(f"old_best.{expected}", result["pending"]["gsm8k"])

    def test_incomplete_arm_or_changed_new_model_inputs(self):
        report = deepcopy(self.report)
        del report["arms"]["old_best"]["datasets"]["gsm8k"]
        report["arms"]["new_optimized"]["datasets"]["longbenchv2"]["input_ids_sha256"] = fx.digest(
            "other"
        )
        result = choose(report)
        self.assertIsNone(result["next_dataset"])
        self.assertEqual(result["pending"]["gsm8k"], ["old_best.missing_dataset"])
        self.assertEqual(result["pending"]["longbenchv2"], ["unpaired_input_ids_sha256"])

    def test_whole_round_not_individual_segments(self):
        report = deepcopy(self.report)
        report["timeout_s"] = 60
        row = report["arms"]["new_native"]["datasets"]["longbenchv2"]
        ns = 60 * queue.context.NS
        row.update(
            segments=[
                dict(first=1, last=1, estimated_ns=ns // 2),
                dict(first=2, last=row["count"], estimated_ns=ns // 2),
            ],
            round_ns=ns,
            estimated_wall_ns=3 * ns,
            timeout_headroom_ns=0,
        )
        result = choose(report)
        self.assertEqual(result["coverage"], 1)
        self.assertEqual(result["pending"]["longbenchv2"], ["new_native.round_timeout"])

    def test_budgets_are_strict_for_wall_inclusive_for_cards(self):
        report = deepcopy(self.report)
        options = dict(completed=("longbenchv2",))
        result = choose(report, **options)
        wall, cards = result["estimated_wall_ns"], result["estimated_card_ns"]
        self.assertEqual(
            choose(report, wall_ns=wall + 1, card_ns=cards, **options)["next_dataset"], "gsm8k"
        )
        self.assertIsNone(choose(report, wall_ns=wall, **options)["next_dataset"])
        report.update(available_ns=wall, feasible=False, reasons=["authorization_window"])
        result = choose(report, card_ns=cards - 1, **options)
        self.assertEqual(
            result["pending"]["gsm8k"], ["authorization_window", "insufficient_card_time"]
        )
        self.assertIsNone(result["next_dataset"])
        self.assertEqual((result["estimated_wall_ns"], result["estimated_card_ns"]), (0, 0))
        report["available_ns"] += 1
        self.assertEqual(choose(report)["next_dataset"], "gsm8k")

    def test_shortest_first_loses_one_suite_and_ties_are_stable(self):
        # A costs (15, 42), B and C each (18, 27), D (33, 51). Only B+C fit together.
        report = deepcopy(self.report)
        report["pending"] = {}
        for i, name in enumerate(queue.ARMS):
            arm = report["arms"][name]
            arm.update(devices=(1, 4, 1)[i], rates=dict(startup_ns=0, release_ns=0))
            sample = arm["datasets"]["gsm8k"]
            for ds, costs in zip(queue.DATASETS, [(1, 3, 1), (3, 1, 2), (3, 1, 2), (8, 2, 1)]):
                ns = costs[i]
                arm["datasets"][ds] = dict(
                    sample,
                    round_ns=ns,
                    estimated_wall_ns=3 * ns,
                    segments=[dict(first=1, last=1, estimated_ns=ns)],
                )
        result = choose(report, wall_ns=37, card_ns=54)
        self.assertEqual((result["coverage"], result["next_dataset"]), (2, "longbenchv2"))
        self.assertEqual(result["pending"]["gsm8k"], ["deferred_budget"])
        self.assertEqual(result["pending"]["mmlu"], ["queued"])
        self.assertEqual(choose(report, wall_ns=36, card_ns=54)["coverage"], 1)
        self.assertEqual(choose(report, wall_ns=37, card_ns=53)["coverage"], 1)
        self.assertEqual(
            choose(report, wall_ns=19, card_ns=27, completed=["longbenchv2"])["next_dataset"],
            "mmlu",
        )

    def test_candidate_history_no_retry_or_cross_candidate_state(self):
        blocked = dict(longbenchv2="previous_timeout")
        result = choose(self.report, completed=["gsm8k"], blocked=blocked)
        self.assertIsNone(result["next_dataset"])
        self.assertEqual(result["coverage"], 0)
        self.assertNotIn("gsm8k", result["pending"])
        self.assertEqual(result["pending"]["longbenchv2"], ["previous_timeout"])
        self.assertEqual(
            choose(self.report, blocked=["gsm8k"])["pending"]["gsm8k"], ["previous_failure"]
        )
        self.assertEqual(choose(self.report)["coverage"], 2)
        for bad in (
            dict(completed=blocked, blocked=blocked),
            dict(blocked=["other"]),
            dict(card_ns=-1),
            dict(wall_ns=True),
        ):
            with self.assertRaises(ValueError):
                choose(self.report, **bad)

    def test_unverifiable_and_empty_reports(self):
        with patch.object(fx.context.inputs, "_encoder", side_effect=ImportError):
            failed = self.fixture.report()
        result = choose(failed)
        self.assertIsNone(result["next_dataset"])
        self.assertEqual(result["pending"]["gsm8k"], failed["reasons"])
        empty = choose(self.fixture.report(self.fixture.request({})))
        self.assertTrue(all(errors == ["missing_dataset"] for errors in empty["pending"].values()))
        self.assertFalse(empty["public_quality_pass"])
