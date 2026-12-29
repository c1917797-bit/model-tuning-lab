"""Independent one-dimensional continuation references for three synthetic GP queries."""

import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    import switch_adaptive_gp as adaptive
finally:
    sys.path.pop(0)


X = np.array([[-0.5], [0.7]])


def _problem(y, middle):
    q = np.array([[-0.7], [middle], [1.2]])
    return np.column_stack([y, [4.0, 4.0], [4.0, 4.0]]), q


def _curve(y, q, first):
    # The companions are constant, so the first task has its own scalar kernel.
    def k(a, b):
        return (0.05 + (y[0] - y[1]) ** 2 / 2) * np.exp(-0.5 * (a - b.T) ** 2)

    w = np.linalg.solve(k(X, X) + 0.01 * np.eye(2), k(X, q)).T
    mean = w @ y
    cov = k(q, q) + 0.01 * np.eye(3) - w @ k(X, q)
    spread = math.sqrt(cov[first, first])
    slope = cov[first] / spread

    # Given the standardized first observation z, each remaining success
    # probability is Phi(a*z + b). A miss means z < cut.
    def line(j):
        sd = math.sqrt(cov[j, j] - slope[j] ** 2)
        return slope[j] / sd, mean[j] / sd

    return -mean[first] / spread, [line(j) for j in range(3) if j != first]


def _integral(function, left, right, points=()):
    # Truncation below -12 removes < 2e-33 mass.
    return quad(
        lambda z: math.exp(-z * z / 2) * function(z) / math.sqrt(2 * math.pi),
        left,
        right,
        points=[x for x in points if left < x < right],
        epsabs=1e-13,
        epsrel=1e-13,
    )[0]


def _unpriced(y, q, first):
    cut, ((a, b), (c, d)) = _curve(y, q, first)
    crossing = (d - b) / (a - c) if a != c else math.inf
    return ndtr(-cut) + _integral(lambda z: ndtr(max(a * z + b, c * z + d)), -12, cut, [crossing])


def _fees(left, right, *, y=(0.0, 0.0)):
    # Invert the decision rule. At rate r an arm is worthwhile exactly when
    # (1/r - terminal)*p(z) exceeds its screen quote. Arrange disjoint winning
    # regions so the optimum and its unconditional costs are known by integration.
    rate = 0.2
    terminal = [2.5, 1.5, 0.6]
    observations, q = _problem(y, -0.4)
    cut, ((a, b), (c, d)) = _curve(y, q, 0)
    assert right is None or (a > 0 and right < cut)
    assert left is None or (c < 0 and left < cut)
    assert left is None or right is None or left <= right

    def p1(z):
        return ndtr(a * z + b)

    def p2(z):
        return ndtr(c * z + d)

    fee1 = (1 / rate - terminal[1]) * p1(right) if right is not None else 1.0
    fee2 = (1 / rate - terminal[2]) * p2(left) if left is not None else 1.0
    select1 = ndtr(cut) - ndtr(right) if right is not None else 0
    select2 = ndtr(left) if left is not None else 0
    gain1 = _integral(p1, right, cut) if right is not None else 0
    gain2 = _integral(p2, -12, left) if left is not None else 0
    one = ndtr(-cut)
    prob = one + gain1 + gain2
    total = prob / rate
    # Choose the initial screen quote so expected success / total equals r.
    base = total - (
        one * terminal[0]
        + select1 * fee1
        + select2 * fee2
        + gain1 * terminal[1]
        + gain2 * terminal[2]
    )
    expected = dict(
        pass_probability=prob,
        continuation_probability=select1 + select2,
        expected_card_seconds=total,
        pass_probability_per_card_second=rate,
    )
    return observations, q, [float(base), float(fee1), float(fee2)], terminal, expected


class AdaptiveContinuation(unittest.TestCase):
    def test_best_first_and_two_distinct_conditional_successors(self):
        for y, middle in (
            ((0.22, 0.0), -0.4),
            ((-0.15, 0.0), 1.05),
            ((0.0, 0.24), 1.05),
            ((-0.15, -0.25), -0.4),
        ):
            with self.subTest(y=y, middle=middle):
                observations, q = _problem(y, middle)
                expected = np.array([_unpriced(y, q, i) for i in range(3)])
                original = None
                for order in ([0, 1, 2], [2, 0, 1]):
                    rows = adaptive.search(
                        X, observations, q[order], calibration=dict(active=False)
                    )
                    self.assertEqual(order[rows[0]["index"]], int(np.argmax(expected)))
                    actual = {order[row["index"]]: row["two"] for row in rows}
                    self.assertEqual(set(actual), {0, 1, 2})
                    for row in rows:
                        self.assertGreater(min(row["task_pass_probability"][1:]), 1 - 1e-14)
                    for i, value in actual.items():
                        self.assertAlmostEqual(value, expected[i], delta=5e-5)
                        if original is not None:
                            self.assertAlmostEqual(value, original[i], delta=1e-12)
                    original = actual

    def _check_prices(self, left, right, y=(0.0, 0.0)):
        observations, q, screen, terminal, expected = _fees(left, right, y=y)
        mask = np.array([[False, right is not None, left is not None], [False] * 3, [False] * 3])
        tolerances = dict(
            pass_probability=0.002, continuation_probability=0.002, expected_card_seconds=0.01
        )
        original = None
        for order in ([0, 1, 2], [2, 0, 1]):
            rows = adaptive.search(
                X,
                observations,
                q[order],
                successors=mask[np.ix_(order, order)].tolist(),
                card_seconds=[screen[i] for i in order],
                pass_costs=[terminal[i] for i in order],
            )
            first = next(row for row in rows if order[row["index"]] == 0)
            for key, value in expected.items():
                with self.subTest(metric=key, order=order):
                    delta = tolerances.get(key, 5e-5) if mask[0].sum() == 2 else 5e-5
                    self.assertAlmostEqual(first[key], value, delta=delta)
                    if original is not None:
                        self.assertAlmostEqual(first[key], original[key], delta=1e-12)
            original = first

    def test_two_successors_with_and_without_a_stop_region(self):
        for left, right in ((-1.24, -0.38), (-0.24, -0.24)):
            with self.subTest(left=left, right=right):
                self._check_prices(left, right)

    def test_single_successor_cut_and_rare_miss(self):
        for y, left, right in (
            ((0.0, 0.0), None, -0.38),
            ((0.0, 0.0), -1.24, None),
            ((0.42, 0.0), None, -2.77),
        ):
            with self.subTest(y=y, left=left, right=right):
                self._check_prices(left, right, y)

    def test_equal_rate_stops_and_nearby_cheaper_action_continues(self):
        # Independent zero-mean tasks and queries have p=1/8. The successor
        # and the first attempt cost the same in expectation when delta=0.
        p = 1 / 8
        for delta in (0.0, -1e-7, 1e-7):
            with self.subTest(delta=delta):
                rows = adaptive.search(
                    X,
                    np.zeros((2, 3)),
                    np.array([[-50.0], [50.0]]),
                    successors=[[False, True], [False, False]],
                    card_seconds=[1.0, 0.75 + delta],
                    pass_costs=[1.0, 3.0],
                )
                first = next(row for row in rows if row["index"] == 0)
                onward = (1 - p) if delta < 0 else 0.0
                passed = p + onward * p
                cost = 1 + p + onward * (0.75 + delta + 3 * p)
                self.assertAlmostEqual(first["continuation_probability"], onward, delta=1e-11)
                self.assertAlmostEqual(first["pass_probability"], passed, delta=1e-11)
                self.assertAlmostEqual(first["expected_card_seconds"], cost, delta=1e-11)
                self.assertAlmostEqual(
                    first["pass_probability_per_card_second"], passed / cost, delta=1e-11
                )


if __name__ == "__main__":
    unittest.main()
