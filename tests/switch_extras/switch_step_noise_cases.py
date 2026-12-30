"""Synthetic paired clocks. No model, timer or worker process is started."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    from switch_step_noise import assess


def blocks(ns=1000):
    arms = ("native", "repeat", "placebo", "patched")
    square = ("0132", "1203", "2310", "3021")
    return [
        dict(
            worker=w,
            block=b,
            order=[arms[int(i)] for i in square[(w + b) % 4]],
            times={a: {f"step{i}": ns for i in range(1, 9)} for a in arms},
        )
        for w in range(2)
        for b in range(8)
    ]


class StepNoise(unittest.TestCase):
    def test_interior_step_can_regress_without_moving_worst_or_decode_gate(self):
        rows = blocks()
        for row in rows:
            for t in row["times"].values():
                t["step2"] = 1500
            row["times"]["placebo"]["step6"] = 1200
        before = deepcopy(rows)
        result = assess(rows, ("placebo",))
        self.assertEqual(rows, before)
        self.assertEqual(result, assess(rows[::-1], ("placebo",)))
        json.dumps(result, allow_nan=False)
        self.assertEqual(len(result), 10)
        self.assertEqual([k for k, v in result.items() if v["veto"]], ["step6"])
        self.assertTrue(result["step6"]["supported"])
        self.assertEqual(result["step6"]["median_drop"], -0.2)
        self.assertAlmostEqual(result["decode"]["median_drop"], -200 / 8500)
        self.assertEqual(result["worst"]["median_drop"], 0)

    def test_repeat_peaks_move_but_each_execution_has_its_own_maximum(self):
        rows = blocks()
        for row in rows:
            row["times"]["patched"]["step3"] = 1080
            row["times"]["placebo"]["step5"] = 1080
        result = assess(rows, ("patched", "placebo"))
        self.assertEqual([k for k, v in result.items() if v["supported"]], ["worst"])
        self.assertEqual(result["worst"]["losses"], 16)
        self.assertEqual(result["worst"]["median_drop"], -0.08)
        self.assertEqual(result["step3"]["median_drop"], -0.04)
        self.assertEqual(result["decode"]["median_drop"], -0.01)

    def test_repeat_reversals_and_native_noise_block_attribution_only(self):
        rows = blocks()
        for i, row in enumerate(rows):
            times = row["times"]
            times["patched"].update(step1=1250, step2=1100, step3=1100)
            times["placebo"]["step1"] = 950
            times["repeat"].update(step2=1100, step3=900 if i < 8 else 1100)
        pooled = assess(rows, ("patched", "placebo"))["step1"]
        self.assertEqual(pooled["by_arm"], {"patched": -0.25, "placebo": 0.05})
        solo = assess(rows, ("patched",))
        self.assertTrue(solo["step1"]["supported"])
        self.assertEqual(solo["step2"]["aa_drop"], -0.1)
        self.assertEqual(solo["step3"]["aa_mad"], 0.1)
        for metric in (pooled, solo["step2"], solo["step3"]):
            self.assertTrue(metric["veto"])
            self.assertFalse(metric["supported"])
            self.assertEqual(metric["losses"], 16)

    def test_worker_order_or_half_can_reverse_a_pooled_slowdown(self):
        for axis in ("worker", "order", "half"):
            rows = blocks()
            adverse = []
            for r in rows:
                r["times"]["patched"]["step1"] = 1200
                order = r["order"]
                if {
                    "worker": r["worker"] == 1,
                    "order": order.index("patched") < order.index("native"),
                    "half": r["block"] >= 4,
                }[axis]:
                    adverse.append(r)
            for row, ns in zip(adverse, [1010] * 4 + [900] * 4):
                row["times"]["patched"]["step1"] = ns
            metric = assess(rows, ("patched",))["step1"]
            self.assertEqual(metric["losses"], 12)
            self.assertLess(metric["median_drop"], -metric["noise_floor"])
            self.assertGreater(
                {
                    "worker": metric["by_worker"]["1"],
                    "order": metric["candidate_first"],
                    "half": metric["by_half"]["1"],
                }[axis],
                0,
            )
            self.assertFalse(metric["supported"])
            self.assertTrue(metric["veto"])

    def test_count_dispersion_and_exact_five_percent_boundaries(self):
        rows = blocks()
        for i, r in enumerate(rows):
            r["times"]["patched"]["step1"] = 1200 if i < 11 else 990
            r["times"]["patched"]["step2"] = 700 if i < 4 else 1060 if i < 10 else 2000
        result = assess(rows, ("patched",))
        self.assertEqual(result["step1"]["losses"], 11)
        self.assertEqual(result["step2"]["noise_floor"], 0.36)
        for key in ("step1", "step2"):
            self.assertTrue(result[key]["veto"])
            self.assertFalse(result[key]["supported"])
        # One nanosecond either side of the limit can round to the same float.
        n = 10**16
        rows = blocks(20 * n)
        for row in rows:
            row["times"]["patched"].update(step1=21 * n - 1, step2=21 * n, step3=21 * n + 1)
        result = assess(rows, ("patched",))
        self.assertFalse(result["step1"]["veto"])
        self.assertTrue(result["step2"]["veto"])
        self.assertFalse(result["step2"]["supported"])
        self.assertTrue(result["step3"]["supported"])

    def test_missing_block_invalid_contrast_or_corrupt_clock(self):
        for arms in ((), ("repeat",), ("patched", "patched"), ("placebo", "patched")):
            with self.assertRaises(ValueError):
                assess(blocks(), arms)
        for change in (
            lambda rows: rows.pop(),
            lambda rows: rows[0].update(rows[1]),
            lambda rows: rows[0].update(worker=False),
            lambda rows: rows[2].update(block=8),
            lambda rows: rows[3]["order"].reverse(),
            lambda rows: rows[4]["times"].pop("placebo"),
            lambda rows: rows[5]["times"]["native"].pop("step2"),
            lambda rows: rows[6]["times"]["repeat"].update(decode=8),
            lambda rows: rows[7]["times"]["patched"].update(step8=True),
            lambda rows: rows[8]["times"]["patched"].update(step8=0),
            lambda rows: rows[9]["times"]["repeat"].update(step1=2**63 - 1),
        ):
            rows = blocks()
            change(rows)
            with self.assertRaises(ValueError):
                assess(rows, ("patched",))
