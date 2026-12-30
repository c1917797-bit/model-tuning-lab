"""Synthetic clocks only. Exercise the predeclared eight-block CPU decision."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    from switch_prefill_metrics import decide


NATIVE = [10] + [1] * 7
PACKED = [10, 6, 1]
PREVIOUS = [8, 8, 1]


def clock(total, last=100):
    return dict(total_ns=total, prefill_ns=total - last, last_ns=last)


def blocks(packed=800, previous=900):
    names = ("native", "repeat", "placebo", "patched")
    square = ("0132", "1203", "2310", "3021")
    return [
        dict(
            worker=w,
            block=b,
            order=[names[int(i)] for i in square[(w + b) % 4]],
            times=dict(
                native=clock(1000),
                repeat=clock(1000),
                placebo=clock(previous),
                patched=clock(packed),
            ),
        )
        for w in range(2)
        for b in range(4)
    ]


class PrefillMetrics(unittest.TestCase):
    def pick(self, rows, expected, *, previous=PREVIOUS):
        before = deepcopy(rows)
        result = decide(rows, NATIVE, PACKED, previous)
        self.assertEqual(rows, before)
        self.assertEqual(result["selected_arm"], expected)
        self.assertEqual(
            result["action"], "retain_native" if expected == "native" else "review_patch"
        )
        cuts = {"native": NATIVE, "patched": PACKED, "placebo": previous}
        self.assertEqual(result["cuts"], cuts[expected])
        self.assertFalse(result["service_evidence"] or result["deployment_permitted"])
        json.dumps(result, allow_nan=False)
        return result["audit"]

    def test_require_direct_support_before_replacing_previous(self):
        audit = self.pick(blocks(), "patched")
        direct = audit["packed_vs_previous"]
        self.assertTrue(direct["passed"])
        self.assertAlmostEqual(direct["total_ns"]["median_drop"], 1 / 9)
        self.assertEqual(direct["total_ns"]["wins"], 8)
        self.assertEqual(direct["total_ns"]["by_worker"], {"0": 1 / 9, "1": 1 / 9})
        # Both routes beat the control but exactly 2% is not above the floor.
        self.pick(blocks(882, 900), "placebo")
        self.pick(blocks(881, 900), "patched")
        self.pick(blocks(1001, 900), "placebo")
        self.pick(blocks(900, 1001), "patched")
        self.pick(blocks(1200, 1001), "native")

    def test_last_step_regression_can_veto_total_savings(self):
        rows = blocks()
        for row in rows:
            row["times"]["placebo"] = clock(900, 80)
        audit = self.pick(rows, "placebo")
        self.assertTrue(audit["patched"]["passed"])
        self.assertTrue(audit["packed_vs_previous"]["last_regression"])
        for row in rows:
            row["times"].update(patched=clock(800, 106), placebo=clock(900, 125))
        audit = self.pick(rows, "native")
        self.assertEqual(audit["patched"]["reason"], "last_regression")
        for row in rows:
            row["times"]["patched"] = clock(800, 105)
        self.pick(rows, "patched")

    def test_tied_schedules_are_eight_blocks_not_two_chances(self):
        audit = self.pick(blocks(800, 1200), "native", previous=PACKED)
        self.assertTrue(audit["patched"]["passed"])
        self.assertEqual(audit["combined"]["total_ns"]["median_drop"], 0)
        self.assertIsNone(audit["packed_vs_previous"])
        for a, b in ((900, 800), (800, 900)):
            total = self.pick(blocks(a, b), "patched", previous=PACKED)["combined"]["total_ns"]
            self.assertEqual((total["wins"], total["median_drop"]), (8, 0.15))
        for limit in (1, 15, 16):
            same = [limit] + [1] * (17 - limit)
            self.assertEqual(decide(blocks(), same, same, same)["selected_arm"], "native")

    def test_positive_overall_but_order_or_worker_reverses(self):
        for split in ("order", "worker"):
            rows = blocks(700, 1100)
            adverse = []
            for row in rows:
                seq = row["order"]
                reverse = seq.index("patched") < seq.index("native")
                if reverse if split == "order" else row["worker"] == 1:
                    adverse.append(row)
            for row, t in zip(adverse, (999, 999, 1100, 1100)):
                row["times"]["patched"] = clock(t)
            audit = self.pick(rows, "native")["patched"]
            stat = audit["total_ns"]
            self.assertGreater(stat["median_drop"], audit["total_floor"])
            self.assertEqual(stat["win_rate"], 0.75)
            value = stat["candidate_first"] if split == "order" else stat["by_worker"]["1"]
            self.assertLess(value, 0)

    def test_noisy_native_and_inadequate_wins(self):
        rows = blocks(930, 1100)
        for row in rows:
            row["times"]["repeat"] = clock(900 if row["block"] % 2 else 1100)
        audit = self.pick(rows, "native")
        self.assertEqual(audit["native_repeat"]["total_ns"]["mad"], 0.1)
        self.assertEqual(audit["patched"]["total_floor"], 0.1)
        rows = blocks(800, 1100)
        for i in (0, 2, 4):
            rows[i]["times"]["patched"] = clock(1000)
        self.assertEqual(self.pick(rows, "native")["patched"]["total_ns"]["wins"], 5)

    def test_other_limits_and_tampered_measurements(self):
        for args in (
            ([9] + [1] * 8, PACKED, PREVIOUS),
            (NATIVE, [6, 10, 1], PREVIOUS),
            (NATIVE, PACKED, [11, 5, 1]),
            (NATIVE, PACKED, [16, 1]),
            (NATIVE, PACKED, [8, 7, 2]),
            (NATIVE, PACKED, [8, 8, True]),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                decide(blocks(), *args)
        for change in (
            lambda rows: rows.pop(),
            lambda rows: rows.__setitem__(7, rows[0]),
            lambda rows: rows[0].update(worker=False),
            lambda rows: rows[4]["order"].reverse(),
            lambda rows: rows[1]["times"].pop("repeat"),
            lambda rows: rows[2]["times"]["native"].update(last_ns=True, prefill_ns=999),
            lambda rows: rows[3]["times"]["patched"].update(total_ns=1),
            lambda rows: rows[6]["times"]["placebo"].update(extra=1),
        ):
            rows = blocks()
            change(rows)
            with self.assertRaises(ValueError):
                decide(rows, NATIVE, PACKED, PREVIOUS)
