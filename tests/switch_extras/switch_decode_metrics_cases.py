"""Synthetic clocks for the eight-step continuation gate, with no model or device."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    from switch_decode_metrics import decide
    import switch_prefill_metrics as old
    from switch_prefill_metrics_cases import blocks


PATCH = ("placebo", "patched")


def samples():
    rows = blocks()
    for row in rows:
        for arm in row["times"]:
            row["times"][arm] = dict(prefill_ns=800 if arm in PATCH else 1200, steps_ns=[100] * 8)
    return rows


class DecodeMetrics(unittest.TestCase):
    def test_six_paired_summaries_and_no_double_count(self):
        rows = samples()
        for row in rows:
            row["times"]["patched"].update(prefill_ns=600, steps_ns=[80] * 8)
        before = deepcopy(rows)
        result = decide(rows)
        self.assertEqual(rows, before)
        self.assertEqual(result, decide(rows[::-1]))
        json.dumps(result, allow_nan=False)
        self.assertTrue(result["passed"])
        self.assertFalse(result["service_evidence"] or result["deployment_permitted"])
        expected = dict(
            total=1 - 1420 / 2000, short=1 - 790 / 1300, decode=0.1, first=0.1, last=0.1, worst=0.1
        )
        self.assertEqual(result["metrics"].keys(), expected.keys())
        for key, drop in expected.items():
            metric = result["metrics"][key]
            self.assertAlmostEqual(metric["median_drop"], drop)
            self.assertEqual((metric["wins"], metric["losses"], metric["mad"]), (8, 0, 0))

    def test_total_and_final_step_alone_hide_a_mid_decode_stall(self):
        rows = samples()
        for row in rows:
            for i, arm in enumerate(PATCH):
                row["times"][arm]["steps_ns"][3 + i] = 200
        # Reconstruct the information available to a total/last-only gate.
        projected = deepcopy(rows)
        for row in projected:
            for arm, t in row["times"].items():
                total = t["prefill_ns"] + sum(t["steps_ns"])
                last = t["steps_ns"][-1]
                row["times"][arm] = dict(total_ns=total, prefill_ns=total - last, last_ns=last)
        aa = old._comparison(projected, None, "repeat")
        self.assertTrue(old._comparison(projected, aa, *PATCH)["passed"])
        result = decide(rows)
        self.assertFalse(result["passed"])
        self.assertEqual(result["metrics"]["total"]["median_drop"], 0.15)
        self.assertEqual(result["metrics"]["last"]["median_drop"], 0)
        self.assertEqual(result["metrics"]["worst"]["median_drop"], -1)
        self.assertCountEqual(result["regressions"], ["decode", "worst"])

    def test_each_five_percent_boundary_independently_holds(self):
        for key, index, added in (
            ("first", 0, 5),
            ("decode", 3, 45),
            ("last", 7, 5),
            ("worst", 2, 10),
        ):
            with self.subTest(key=key):
                rows = samples()
                for row in rows:
                    for arm, t in row["times"].items():
                        t["steps_ns"][2] = 200
                        if arm in PATCH:
                            t["steps_ns"][index] += added
                result = decide(rows)
                self.assertEqual(result["regressions"], [key])
                self.assertTrue(result["total_supported"])
                self.assertFalse(result["passed"])
                for row in rows:
                    for arm in PATCH:
                        row["times"][arm]["steps_ns"][index] -= 1
                self.assertTrue(decide(rows)["passed"])

    def test_noise_cannot_waive_the_first_step_guard(self):
        rows = samples()
        for row in rows:
            for arm in PATCH:
                row["times"][arm]["steps_ns"][0] = 80 if row["worker"] else 130
        result = decide(rows)
        first = result["metrics"]["first"]
        self.assertEqual((first["losses"], first["median_drop"], first["mad"]), (4, -0.05, 0.25))
        self.assertTrue(result["total_supported"])
        self.assertIn("first", result["regressions"])
        self.assertFalse(result["passed"])

    def test_order_and_native_noise_can_refuse_a_positive_median(self):
        rows = samples()
        for row in rows:
            for arm in PATCH:
                if row["order"].index(arm) < row["order"].index("native"):
                    row["times"][arm]["prefill_ns"] = 1210
        result = decide(rows)
        stat = result["metrics"]["total"]
        self.assertEqual(stat["wins"], 6)
        self.assertGreater(stat["median_drop"], result["total_floor"])
        self.assertLess(stat["candidate_first"], 0)
        self.assertFalse(result["passed"])
        rows = samples()
        for row in rows:
            row["times"]["repeat"]["prefill_ns"] += 400 if row["block"] % 2 else -400
        result = decide(rows)
        self.assertEqual(result["total_floor"], 0.2)
        self.assertFalse(result["passed"])

    def test_malformed_block_or_derived_clock_is_not_a_measurement(self):
        for change in (
            lambda r: r.pop(),
            lambda r: r[0].update(r[1]),
            lambda r: r[0].update(block=False),
            lambda r: r[0].update(worker=2),
            lambda r: r[0].update(extra=True),
            lambda r: r[1]["order"].reverse(),
            lambda r: r[2]["times"].pop("repeat"),
            lambda r: r[3]["times"]["native"].update(total_ns=2000),
            lambda r: r[4]["times"]["patched"].update(prefill_ns=2**63 - 1),
            lambda r: r[5]["times"]["placebo"]["steps_ns"].pop(),
            lambda r: r[6]["times"]["repeat"].update(steps_ns=[True] * 8),
            lambda r: r[7]["times"]["native"].update(prefill_ns=0),
        ):
            rows = samples()
            change(rows)
            with self.assertRaises(ValueError):
                decide(rows)
