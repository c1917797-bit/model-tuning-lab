"""Synthetic clocks for source/executor isolation. No model or device access."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    from switch_onset_metrics import decide


def blocks(nn=1000, np=1000, pn=1000, pp=1000):
    arms = ("nn", "np", "pn", "pp")
    square = ("0132", "1203", "2310", "3021")
    return [
        dict(
            worker=w,
            block=b,
            order=[arms[int(i)] for i in square[(w + b) % 4]],
            times=dict(nn=nn, np=np, pn=pn, pp=pp),
        )
        for w in range(2)
        for b in range(8)
    ]


class OnsetMetrics(unittest.TestCase):
    def test_equal_diagonal_can_hide_two_large_opposing_effects(self):
        rows = blocks(1000, 800, 1250, 1000)
        before = deepcopy(rows)
        report = decide(rows)
        self.assertEqual(rows, before)
        self.assertEqual(decide(rows[::-1]), report)
        json.dumps(report, allow_nan=False)
        self.assertFalse(report["deployment_permitted"] or report["service_evidence"])
        self.assertEqual(report["interaction"]["median_drop"], 0)
        source, executor = report["source"], report["executor"]
        self.assertEqual(source["status"], "consistent_slowdown")
        self.assertEqual(executor["status"], "consistent_improvement")
        self.assertEqual(source["edges"].keys(), {"pn_vs_nn", "pp_vs_np"})
        self.assertEqual(executor["edges"].keys(), {"np_vs_nn", "pp_vs_pn"})
        for edge in source["edges"].values():
            self.assertEqual((edge["losses"], edge["median_drop"]), (16, -0.25))
        for edge in executor["edges"].values():
            self.assertEqual((edge["wins"], edge["median_drop"]), (16, 0.2))

    def test_sign_flip_is_not_a_main_effect(self):
        # The apparent 10% endpoint gain masks slowdowns in both single changes.
        report = decide(blocks(1000, 1300, 1400, 900))
        for key in ("source", "executor"):
            self.assertEqual(report[key]["status"], "interaction")
            self.assertEqual(report[key]["opposite_blocks"], 16)
        self.assertAlmostEqual(report["interaction"]["median_drop"], 1 - 900000 / 1820000)
        self.assertEqual(decide(blocks(pn=900, pp=1001))["source"]["status"], "direction_conflict")
        self.assertEqual(decide(blocks(pn=800))["source"]["status"], "inconclusive")

    def test_strict_threshold_in_both_directions(self):
        for ns, status in (
            (949, "consistent_improvement"),
            (950, "inconclusive"),
            (1050, "inconclusive"),
            (1051, "consistent_slowdown"),
        ):
            result = decide(blocks(pn=ns, pp=ns))
            self.assertEqual(result["source"]["status"], status)
            self.assertEqual(result["executor"]["status"], "inconclusive")

    def test_twelve_wins_are_insufficient_if_worker_or_order_reverses(self):
        for split in ("worker", "order"):
            rows = blocks(pn=500, pp=500)
            adverse = []
            for row in rows:
                seq = row["order"]
                reverse = seq.index("pn") < seq.index("nn")
                if (split == "order" and reverse) or (split == "worker" and row["worker"] == 0):
                    adverse.append(row)
            for row, t in zip(adverse, [999] * 4 + [1100] * 4):
                row["times"].update(pn=t, pp=t)
            result = decide(rows)["source"]
            edge = result["edges"]["pn_vs_nn"]
            self.assertEqual(edge["wins"], 12)
            self.assertGreater(edge["median_drop"], edge["floor"])
            self.assertLess(
                edge["candidate_first"] if split == "order" else edge["by_worker"]["0"], 0
            )
            self.assertEqual(result["status"], "inconclusive")

    def test_disjoint_failures_and_high_mad_do_not_prove_consistency(self):
        rows = blocks(pn=800, pp=800)
        for row in rows:
            if row["block"] % 4 == 0:
                row["times"].update(pn=1010, pp=1010)
        self.assertEqual(decide(rows)["source"]["status"], "consistent_improvement")
        for row in rows:
            row["times"]["pp"] = 1010 if row["block"] % 4 == 1 else 800
        result = decide(rows)["source"]
        self.assertTrue(all(e["supported"] for e in result["edges"].values()))
        self.assertEqual((result["joint_wins"], result["status"]), (8, "inconclusive"))
        for row, t in zip(rows, [1700] * 4 + [900] * 6 + [650] * 6):
            row["times"].update(pn=t, pp=t)
        edge = decide(rows)["source"]["edges"]["pn_vs_nn"]
        self.assertEqual((edge["wins"], edge["median_drop"], edge["mad"]), (12, 0.1, 0.25))
        self.assertFalse(edge["supported"])

    def test_refuse_tampering(self):
        for change in (
            lambda r: r.pop(),
            lambda r: r[0].update(r[1]),
            lambda r: r[0].update(worker=False),
            lambda r: r[4].update(block=8),
            lambda r: r[0].update(extra=True),
            lambda r: r[1]["order"].reverse(),
            lambda r: r[2]["times"].pop("nn"),
            lambda r: r[3]["times"].update(bogus=1),
            lambda r: r[4]["times"].update(pp=True),
            lambda r: r[5]["times"].update(np=0),
            lambda r: r[6]["times"].update(pn=1.5),
            lambda r: r[7]["times"].update(nn=2**63),
        ):
            rows = blocks()
            change(rows)
            with self.assertRaises(ValueError):
                decide(rows)
