"""Synthetic, offline checks for the all-pairs diagnostic."""
from copy import deepcopy
from itertools import permutations
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import cross298 as x


def runs(one, two):
    """one prompts are constant, two change in round 3, the rest change every time."""
    out = []
    for r in range(3):
        trial = []
        for i in range(32):
            seq = [12345678+i]*512
            variant = 0 if i < one else int(r == 2) if i < one+two else r
            seq[505] += 100*variant
            trial.append(tuple(seq))
        out.append(trial)
    return out


def archive():
    arms = {}
    pairs = []
    free = []
    for r in range(1, 4):
        pair = []
        trial = []
        for name in "AB":
            owner = name+str(r)
            pair.append(dict(owner=owner, receipt="receipt-"+owner, protocol="p", inputs="i",
                             argv="arg", base_env="e"))
            responses = [dict(request_sha256="hash"+str(i), output_token_ids=[i+r]*512)
                         for i in range(34)]
            if name == "B":
                responses[0]["output_token_ids"][1] += 1
                responses[1]["output_token_ids"][50] += 1
                responses[-1]["output_token_ids"][505] += 1
            body = tuple(row["request_sha256"] for row in responses)
            arms[owner] = body, responses
            trial.append(responses)
        pairs.append(pair)
        free.append(x.compare_streams(x.fc.KEYS, *trial))
    return dict(pairs=pairs, free_schedule=free), arms


def reopen(report, arms):
    def service(base, k, number, arm, rec):
        return arms[rec["owner"]]
    with patch.object(x, "_report", return_value=report), patch.object(x, "_service", service):
        return x._read(Path.cwd(), 32, set())


class Cross(unittest.TestCase):
    def test_histograms_and_blind_limit(self):
        for one, two, floor, pair_exact in ((19, 10, 16, 67), (3, 7, 51, 16)):
            a = runs(one, two)
            result = x.summarize(a, a)
            bound = result["blind_reference"]["A"]
            self.assertEqual(bound["sequence_misses_lower"], floor)
            self.assertEqual(bound["position_misses_lower"], floor)
            self.assertEqual(bound["sequence_upper"], 96-floor)
            self.assertEqual(result["AA"]["distinct_pairs"]["exact"], pair_exact)
            # A matched round may beat the independent bound.
            self.assertEqual(result["AB"]["paired"]["exact"], 96)
            self.assertLessEqual(result["AB"]["all_cells"]["exact"], 3*(96-floor))
            self.assertNotIn("12345678", json.dumps(result, allow_nan=False))

    def test_disagreeing_positions_not_first_difference_or_numeric_id_distance(self):
        a = runs(32, 0)
        b = deepcopy(a)
        y = list(b[1][3])
        y[0] += 9000
        y[505] += 1000000
        y[511] += 1
        b[1][3] = tuple(y)
        result = x.summarize(a, b)
        self.assertEqual(result["AB"]["exact"], [[32, 31, 32]]*3)
        self.assertEqual(result["AB"]["position_differences"], [[0, 3, 0]]*3)
        self.assertEqual(result["AB"]["paired"]["position_differences"], 3)
        self.assertEqual(result["AB"]["cross_round"]["position_differences"], 6)
        self.assertEqual(result["AB"]["all_cells"]["positions"], 9*32*512)
        self.assertEqual(result["BB"]["distinct_pairs"]["position_differences"], 6)
        self.assertEqual(result["outside_native"], 1)

    def test_round_order_never_reoptimized(self):
        a = runs(0, 0)
        for p in permutations(range(3)):
            b = [a[j] for j in p]
            mat = x.summarize(a, b)["AB"]
            self.assertEqual(mat["exact"], [[32*int(i == j) for j in p] for i in range(3)])
            self.assertEqual(mat["paired"]["exact"], 32*sum(i == j for i, j in enumerate(p)))
            self.assertEqual(mat["all_cells"]["exact"], 96)

    def test_position_ceiling_is_not_sequence_ceiling(self):
        a = runs(32, 0)
        for i in range(3):
            seq = list(a[i][0])
            seq[100*i] += 1
            a[i][0] = tuple(seq)
        bound = x._bound(a)
        self.assertEqual(bound["sequence_misses_lower"], 2)
        self.assertEqual(bound["position_misses_lower"], 3)
        self.assertEqual(bound["position_upper"], 96*512-3)

    def test_warmups_verified_and_excluded(self):
        report, arms = archive()
        a, b = reopen(report, arms)
        result = x.summarize(a, b)
        self.assertEqual(result["AB"]["paired"]["exact"], 93)
        self.assertEqual(result["AB"]["paired"]["position_differences"], 3)
        self.assertEqual(result["AB"]["paired"]["positions"], 96*512)
        arms["B1"][1][0]["output_token_ids"][1] -= 1
        with self.assertRaisesRegex(ValueError, "diagonal"):
            reopen(report, arms)

    def test_reject_swapped_prompts_and_truncated_stream(self):
        for change in ("swap", "shorten", "reuse", "protocol"):
            report, arms = archive()
            body, rows = arms["B3"]
            if change == "swap":
                rows[5], rows[7] = rows[7], rows[5]
            elif change == "shorten":
                rows[10]["output_token_ids"].pop()
            elif change == "reuse":
                report["pairs"][2][1]["receipt"] = report["pairs"][0][1]["receipt"]
            else:
                report["pairs"][2][1]["protocol"] = "other"
            with self.subTest(change=change), self.assertRaises(ValueError):
                reopen(report, arms)

    def test_reject_wrong_original_native(self):
        report, _ = archive()
        original = deepcopy(report)
        original["pairs"][0][0]["owner"] = "other"
        with patch.object(x, "_report", side_effect=[report, original]):
            with self.assertRaisesRegex(ValueError, "original S206"):
                x._read(Path.cwd(), 64, set())


if __name__ == "__main__":
    unittest.main()
