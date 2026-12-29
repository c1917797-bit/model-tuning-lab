"""Numerical checks for the paired GP acquisition, independent of hardware and timing."""

import itertools
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_planner as planner
finally:
    sys.path.pop(0)


def _by_index(scores):
    return {s["index"]: s for s in scores}


class SharedDraws(unittest.TestCase):
    x = [[-1.0], [1.0]]
    q = [[-2.0], [2.0]]
    miss = [[-0.001] * 3] * 2
    none = [[False, False], [False, False]]
    both = [[False, True], [True, False]]

    def test_exact_zero_mean_probability_and_duplicate_predictions(self):
        # With constant responses the task covariance is diagonal. Each
        # centered, independent Gaussian margin passes with probability 1/2.
        for m in (1, 2, 3, 4):
            scores = planner.search(self.x, [[0] * m] * 2, self.q + self.q)
            self.assertEqual({s["one"] for s in scores}, {2.0**-m})
            self.assertEqual(len({s["two"] for s in scores}), 1)

    def test_symmetric_failed_history_prefers_half_price_in_both_orders(self):
        # In the previous seed-7 loop the two symmetric one-step estimates
        # were 8/128 and 17/128. In that order even a 2x price was rewarded.
        for mask in (self.none, self.both):
            for q, costs in ((self.q, [1, 2]), (self.q[::-1], [2, 1])):
                rows = planner.search(self.x, self.miss, q, successors=mask, card_seconds=costs)
                self.assertEqual(costs[rows[0]["index"]], 1)
                self.assertEqual(rows[0]["one"], rows[1]["one"])
                self.assertEqual(rows[0]["two"], rows[1]["two"])
                self.assertGreater(rows[0][planner.EFFICIENCY], rows[1][planner.EFFICIENCY])
                for row in rows:
                    c = costs[row["index"]]
                    self.assertAlmostEqual(
                        row["expected_card_seconds"], c + (3 - c) * row["continuation_probability"]
                    )
                    self.assertAlmostEqual(
                        row[planner.EFFICIENCY],
                        row["pass_probability"] / row["expected_card_seconds"],
                    )
                    self.assertLessEqual(row["continuation_probability"], 1 - row["one"])
                    if mask == self.none:
                        self.assertEqual(row["two"], row["one"])
                        self.assertEqual(row["expected_card_seconds"], c)

    def test_compare_old_position_noise_to_the_independent_gaussian_oracle(self):
        scores = _by_index(
            planner.search(
                self.x, self.miss, self.q, successors=self.none, calibration={"active": False}
            )
        )
        # Reproduce the old sampling order only for this diagonal posterior.
        # Each i used its own outer draws and discarded the masked j draws.
        old, rng = [], np.random.default_rng(7)
        for i in range(2):
            trial = scores[i]
            margin = trial["margins"] + rng.standard_normal((128, 3)) * trial["sd"]
            old.append(float((margin >= 0).all(axis=1).mean()))
            rng.standard_normal((128, 3))
        exact = math.prod(scores[0]["task_pass_probability"])
        self.assertAlmostEqual(exact, 0.1243453420960707)
        self.assertEqual(old, [8 / 128, 17 / 128])
        self.assertGreater(old[1] / 2, old[0])
        for i, score in scores.items():
            self.assertLess(abs(score["one"] - exact), abs(old[i] - exact))

    def test_default_one_step_agrees_with_independent_task_order(self):
        rows = planner.search(
            self.x,
            [[-0.05] * 3] * 2,
            [[10.0], [2.0]],
            successors=self.none,
            calibration={"active": False},
        )
        exact = {s["index"]: math.prod(s["task_pass_probability"]) for s in rows}
        self.assertAlmostEqual(exact[0], 0.125)
        self.assertAlmostEqual(exact[1], 0.09504796753589337)
        self.assertEqual(rows[0]["index"], 0)
        self.assertGreater(rows[0]["one"], rows[1]["one"])

    def test_independent_pair_union_and_optional_continuation(self):
        # All cross-kernels underflow. Both candidates have three independent,
        # centered margins, so trying both passes with P(A or B) = 15/64.
        a, b = planner.search(
            self.x, self.miss, [[-50], [50]], successors=self.both, card_seconds=[1, 2]
        )
        self.assertEqual([a["index"], b["index"]], [0, 1])
        for row in (a, b):
            self.assertEqual(row["one"], 1 / 8)
            self.assertEqual(row["two"], 1 - (1 - 1 / 8) ** 2)
        # With costs 1,2 the more expensive follow-up is never useful. With
        # costs 2,1 every first-step failure justifies the cheaper follow-up.
        self.assertEqual(a["continuation_probability"], 0)
        self.assertEqual(a["expected_card_seconds"], 1)
        self.assertEqual(a["pass_probability"], 1 / 8)
        self.assertEqual(b["continuation_probability"], 7 / 8)
        self.assertEqual(b["expected_card_seconds"], 2 + 7 / 8)
        self.assertEqual(b["pass_probability"], b["two"])

    def test_draw_count_and_non_divisible_tail(self):
        for n in (1, 7, 8, 15, 128, 131):
            sample = planner._innovations(np.random.default_rng(7), n, 3)
            self.assertEqual(sample.shape, (n, 3))
            self.assertTrue(np.isfinite(sample).all())
            repeated = planner._innovations(np.random.default_rng(7), n, 3)
            np.testing.assert_array_equal(sample, repeated)
        for bad in (0, -1, True, 8.5):
            with self.assertRaisesRegex(ValueError, "draws"):
                planner.search(self.x, self.miss, self.q, draws=bad)

    def test_reorder_masks_and_append_unreachable_candidate(self):
        x = [[0.0], [0.2], [1.1]]
        y = [[0.1, -0.02, 0.06], [0.04, 0.01, -0.2], [-0.08, 0.1, 0.09]]
        q = [[0.1], [0.5], [1.4], [0.7]]
        costs = [1, 4, 3, 8]
        state = dict(active=True, bias_z=[0.1, -0.3, 0.2], scale=[1.0, 1.4, 1.2])

        def score(ids):
            mask = [[i != j and costs[i] + costs[j] <= 5 for j in ids] for i in ids]
            ranked = planner.search(
                x,
                y,
                [q[i] for i in ids],
                successors=mask,
                card_seconds=[costs[i] for i in ids],
                calibration=state,
            )
            result = {}
            for s in ranked:
                i = ids[s["index"]]
                result[i] = []
                for row in (s, s["raw_gp"]):
                    result[i].append(
                        [
                            row[k]
                            for k in (
                                "one",
                                "two",
                                "pass_probability",
                                "expected_card_seconds",
                                "continuation_probability",
                                planner.EFFICIENCY,
                            )
                        ]
                    )
                    self.assertGreaterEqual(row["two"], row["one"])
                    self.assertLessEqual(row["expected_card_seconds"], max(costs[i], 5))
                    if costs[i] == 8:
                        self.assertEqual(row["two"], row["one"])
            return result

        ref = score([0, 1, 2])
        for order in itertools.permutations(range(3)):
            for ids in (list(order), [3, *order]):
                current = score(ids)
                for i in ref:
                    self.assertEqual(current[i], ref[i])

    def test_coupled_raw_and_corrected_draws_and_monotonic_masks(self):
        q = [[-0.1], [0.3], [0.7]]
        y = [[-0.1, 0.15, 0.07], [0.04, 0.02, -0.2]]
        identity = dict(active=True, bias_z=[0] * 3, scale=[1] * 3)
        full = _by_index(planner.search(self.x, y, q, calibration=identity))
        for bits in itertools.product((False, True), repeat=2):
            mask = [[False, *bits], [False] * 3, [False] * 3]
            scores = _by_index(planner.search(self.x, y, q, successors=mask, calibration=identity))
            for i, row in scores.items():
                self.assertEqual(row["raw_gp"], {k: v for k, v in row.items() if k != "raw_gp"})
                self.assertEqual(row["one"], full[i]["one"])
                self.assertLessEqual(row["two"], full[i]["two"])
                if not any(mask[i]):
                    self.assertEqual(row["two"], row["one"])


if __name__ == "__main__":
    unittest.main()
