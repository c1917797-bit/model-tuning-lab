"""Combinatorial reference cases for simultaneous CPU step diagnostics."""

from copy import deepcopy
from itertools import product
import json
from math import comb
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from switch_step_noise_cases import blocks

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    from switch_guard_signs import BLOCK_MASKS, SQUARE_MASKS, audit


class GuardSigns(unittest.TestCase):
    def test_all_ties_keep_every_flip_and_identical_steps_share_one_flip(self):
        rows = blocks()
        equal = audit(rows, "native", ("repeat",))
        self.assertEqual(len(equal), 8)
        for item in equal.values():
            self.assertEqual(
                item, dict(score=0, block_tail=65536, block_max_tail=65536, square_max_tail=16)
            )
        for row in rows:
            row["times"]["repeat"] = dict.fromkeys(row["times"]["repeat"], 1001)
        slow = audit(rows, "native", ("repeat",))
        for item in slow.values():
            self.assertEqual(
                item, dict(score=16, block_tail=1, block_max_tail=1, square_max_tail=1)
            )
            self.assertGreater(item["square_max_tail"] / SQUARE_MASKS, 0.05)

    def test_different_positions_cross_the_nominal_line_after_max_correction(self):
        rows = blocks()
        for i in range(10):
            rows[i]["times"]["patched"]["step3" if i < 5 else "step5"] += 1
        before = deepcopy(rows)
        result = audit(rows, "native", ("patched",))
        self.assertEqual(rows, before)
        self.assertEqual(result, audit(rows[::2] + rows[1::2], "native", ("patched",)))
        json.dumps(result, allow_nan=False)
        # Either five-block subset must have all positive flips. Their
        # intersection fixes ten signs. The square subsets share one square.
        for key in ("step3", "step5"):
            item = result[key]
            self.assertEqual(item["score"], 5)
            self.assertEqual(item["block_tail"], 2**11)
            self.assertEqual(item["block_max_tail"], 2 * 2**11 - 2**6)
            self.assertLess(item["block_tail"] / BLOCK_MASKS, 0.05)
            self.assertGreater(item["block_max_tail"] / BLOCK_MASKS, 0.05)
            self.assertEqual(item["square_max_tail"], 6)

    def test_same_block_counts_but_loss_clustering_changes_square_tail(self):
        for clustered in (False, True):
            rows = blocks()
            for i, row in enumerate(rows):
                faster = i >= 12 if clustered else i % 4 == 3
                row["times"]["placebo"]["step8"] += -1 if faster else 1
            item = audit(rows, "native", ("placebo",))["step8"]
            self.assertEqual(item["score"], 8)
            self.assertEqual(item["block_tail"], sum(comb(16, i) for i in range(5)))
            self.assertEqual(item["block_max_tail"], item["block_tail"])
            self.assertEqual(item["square_max_tail"], 5 if clustered else 1)

    def test_signed_dependence_matches_independent_small_enumeration(self):
        rows = blocks()
        effects = [(1, -1, 0), (1, 1, -1), (-1, 0, 1), (0, -1, -1)]
        for i, effect in enumerate(effects):
            for j, sign in enumerate(effect, 1):
                rows[4 * i]["times"]["placebo"][f"step{j}"] += sign
        result = audit(rows, "patched", ("placebo",))
        for j in range(3):
            actual = sum(e[j] for e in effects)
            raw = adjusted = 0
            for mask in product((-1, 1), repeat=4):
                scores = [sum(s * e[k] for s, e in zip(mask, effects)) for k in range(3)]
                raw += scores[j] >= actual
                adjusted += max(0, *scores) >= actual
            item = result[f"step{j + 1}"]
            self.assertEqual(item["score"], actual)
            self.assertEqual(item["block_tail"], raw * 2**12)
            self.assertEqual(item["block_max_tail"], adjusted * 2**12)
            self.assertEqual(item["square_max_tail"], adjusted)

    def test_repeated_schedule_uses_exact_mean_and_one_vote(self):
        n = 2**62
        rows = blocks(1)
        for row in rows:
            for clock in row["times"].values():
                clock["step1"] = n
            row["times"]["patched"]["step1"] += 3
            row["times"]["placebo"]["step1"] -= 2
        result = audit(rows, "native", ("patched", "placebo"))
        self.assertEqual(result["step1"]["score"], 16)
        self.assertEqual(result["step1"]["block_tail"], 1)
        self.assertEqual(audit(rows, "patched", ("placebo",))["step1"]["score"], -16)

    def test_incomplete_square_and_invalid_contrast_are_rejected(self):
        for ref, arms in (
            ("native", ("native",)),
            ("patched", ("repeat",)),
            ("repeat", ("patched",)),
            ("native", ("patched", "patched")),
            ("native", ()),
        ):
            with self.assertRaises(ValueError):
                audit(blocks(), ref, arms)
        for change in (
            lambda r: r.pop(),
            lambda r: r[1].update(r[0]),
            lambda r: r[2].pop("order"),
            lambda r: r[3]["order"].reverse(),
            lambda r: r[4]["times"]["patched"].pop("step8"),
            lambda r: r[5]["times"]["native"].update(step2=True),
        ):
            rows = blocks()
            change(rows)
            with self.assertRaises(ValueError):
                audit(rows, "native", ("patched",))
