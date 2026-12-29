"""Small deterministic GP designs isolate fixed pairs from adaptive continuation."""

from itertools import permutations
import unittest

import numpy as np

from switch_acquisition_cases import _by_index, planner


class PairSymmetry(unittest.TestCase):
    outer = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    inner = np.array([[-1.0], [1.0]])

    def scores(self, means, edges, cov=None, *, swap=False):
        n = len(means)
        mask = np.zeros((n, n), dtype=bool)
        for i, j in edges:
            mask[i, j] = True
        first, second = (self.inner, self.outer) if swap else (self.outer, self.inner)
        return _by_index(
            planner._acquire(
                np.array(means, dtype=float),
                np.eye(n) if cov is None else cov,
                1,
                first,
                second,
                mask,
                None,
            )
        )

    def test_legal_pair_shares_union_without_opening_a_reverse_edge(self):
        # Independent margins, but the outer grid estimates P(A)=3/4 and
        # the conditional grid estimates P(A)=1. The old directed scores
        # are 3/4 + (1/4)(1/2) and 1/2 + (1/2)(1), averaging to 15/16.
        for edges in ([], [(0, 1)], [(1, 0)], [(0, 1), (1, 0)]):
            rows = self.scores([1.5, 0], edges)
            for i, one in enumerate((0.75, 0.5)):
                self.assertEqual(rows[i]["one"], one)
                expected = 15 / 16 if (i, 1 - i) in edges else one
                self.assertEqual(rows[i]["two"], expected)

    def test_frechet_limits_use_outer_marginals(self):
        # The unbounded symmetric averages here would be 15/16 and 9/16.
        for other, expected in ((1.5, 1.0), (-1.5, 0.5)):
            scores = self.scores([0, other], [(0, 1), (1, 0)], swap=True)
            self.assertEqual([scores[i]["two"] for i in range(2)], [expected, expected])

    def test_an_extra_useless_choice_cannot_lose_a_fixed_pair(self):
        scores = self.scores([1.5, 0, -100], [(0, 1), (0, 2)])
        self.assertEqual(scores[0]["two"], 15 / 16)
        self.assertEqual(scores[2]["two"], 0)

    def test_observed_miss_can_still_change_the_best_successor(self):
        # Given the first margin x, residual SD=1 and successor means
        # -1.75 - x/2 and 0.25 + x. For misses x=-2 and -1 the preferred
        # successor switches. A fixed choice misses one of these opportunities.
        means = [0, -1.75, 0.25]
        cov = np.array([[1, -0.5, 1], [-0.5, 1.25, -0.5], [1, -0.5, 2]])
        left = self.scores(means, [(0, 1)], cov)[0]["two"]
        right = self.scores(means, [(0, 2)], cov)[0]["two"]
        best = self.scores(means, [(0, 1), (0, 2)], cov)[0]
        self.assertAlmostEqual(left, 11 / 16)
        self.assertAlmostEqual(right, 10 / 16)
        self.assertGreater(best["two"], max(left, right))
        # The maximum continuation cannot exceed the sum of individual
        # continuation gains. Count the initial success just once.
        self.assertLessEqual(best["two"], left + right - best["one"] + 1e-14)
        duplicate = self.scores([1.5, 0, 0], [(0, 1), (0, 2)])
        self.assertAlmostEqual(duplicate[0]["two"], 15 / 16)

    def test_calibrated_and_raw_unions_are_separate_and_permutation_invariant(self):
        x = [[-1.0], [1.0]]
        y = [[-0.1, 0.15, 0.07], [0.04, 0.02, -0.2]]
        q = [[-0.1], [0.7], [0.3]]
        state = dict(active=True, bias_z=[0.1, -0.3, 0.2], scale=[1.0, 1.4, 1.2])
        # Only the unpriced objective shares estimates. With a price, the
        # directed conditional policies remain the original two quadratures.
        priced = planner.search(
            x,
            y,
            q[:2],
            successors=[[False, True], [True, False]],
            card_seconds=[1, 2],
            calibration=state,
        )
        expected = []
        for rows in (priced, [row["raw_gp"] for row in priced]):
            left, right = rows
            self.assertNotEqual(left["two"], right["two"])
            expected.append((left["two"] + right["two"]) / 2)
        self.assertNotEqual(*expected)
        for row in planner.search(x, y, q[:2], calibration=state):
            self.assertAlmostEqual(row["two"], expected[0])
            self.assertAlmostEqual(row["raw_gp"]["two"], expected[1])
        for order in permutations(range(3)):
            mask = [[{i, j} == {0, 1} for j in order] for i in order]
            result = planner.search(x, y, [q[i] for i in order], successors=mask, calibration=state)
            for row in result:
                for value, union in zip((row, row["raw_gp"]), expected):
                    blocked = order[value["index"]] == 2
                    self.assertAlmostEqual(value["two"], value["one"] if blocked else union)


if __name__ == "__main__":
    unittest.main()
