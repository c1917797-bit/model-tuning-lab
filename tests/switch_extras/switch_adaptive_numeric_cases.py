"""Numerical oracles for multi-task acquisition. No model or device measurements."""

import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr, owens_t

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    import switch_adaptive_gp as adaptive
    import switch_planner as legacy
finally:
    sys.path.pop(0)


X = [[-1.0], [1.0]]
BOTH = [[False, True], [True, False]]
STATE = dict(active=True, bias_z=[0.1, -0.3, 0.2], scale=[1.0, 1.4, 1.2])
TOL = 5e-5
VECTORS = ([0.2, 0.1, 0.15], [0.25, 0.25, -0.11], [0.3, -0.17, 0.09])


def _kernel(x, y):
    return 0.05 * math.exp(-0.5 * (x - y) ** 2)


def _weights(x):
    # Constant observations imply independent tasks. Each two-point training
    # covariance has diagonal 0.05 + 0.01 and off-diagonal K(-1, 1).
    k = _kernel(-1, 1)
    a, b = _kernel(x, -1), _kernel(x, 1)
    det = 0.06**2 - k**2
    return (0.06 * a - k * b) / det, (0.06 * b - k * a) / det


def _projection(x, y):
    a, b = _weights(x)
    return a * _kernel(y, -1) + b * _kernel(y, 1)


def _margins(x, level, state=None):
    sd = math.sqrt(0.06 - _projection(x, x))
    z = level * sum(_weights(x)) / sd
    if not state:
        return [z] * 3, sd
    return [(z + b) / s for b, s in zip(state["bias_z"], state["scale"])], sd


def _joint(a, b, rho):
    """Two normal marginals for one task, integrated by conditioning on the first."""
    residual = math.sqrt(1 - rho**2)

    def density(x):
        return math.exp(-(x**2) / 2) * ndtr((b - rho * x) / residual) / math.sqrt(2 * math.pi)

    return quad(density, -math.inf, a, epsabs=1e-12, epsrel=1e-12)[0]


def _pair(x, y, level, state=None):
    left, sx = _margins(x, level, state)
    right, sy = _margins(y, level, state)
    # Positive diagonal calibration leaves the correlations unchanged.
    rho = (_kernel(x, y) - _projection(x, y)) / (sx * sy)
    pa, pb = math.prod(ndtr(left)), math.prod(ndtr(right))
    both = math.prod(_joint(a, b, rho) for a, b in zip(left, right))
    return (pa, pb), pa + pb - both


def _centered(v):
    # Training rows +/-v give task covariance 2vv' + .05 I. At a distant
    # candidate the mean vanishes and the observation adds another .01 I.
    angles = [
        math.asin(2 * a * b / math.sqrt((0.06 + 2 * a**2) * (0.06 + 2 * b**2)))
        for a, b in zip(v, v[1:] + v[:1])
    ]
    return 1 / 8 + sum(angles) / (4 * math.pi)


class AdaptiveNumerics(unittest.TestCase):
    def test_conditional_grid_matches_flat_pairs_across_chunks(self):
        # The conditional noise grid is independent of the path count.
        # Compare with the fully expanded tensor, including the last partial chunk.
        rng = np.random.default_rng(42)
        for rho in (-0.4, 0.2, 0.6, 0.85):
            with self.subTest(rho=rho):
                residual = np.full((3, 3), rho)
                np.fill_diagonal(residual, 1)
                center = rng.standard_normal((1057, 3)) + [0.2, -0.5, 0.8]
                order = np.argsort(center.mean(axis=0), kind="stable")
                lower = np.linalg.cholesky(residual[np.ix_(order, order)])
                nodes, weights = adaptive._grid(2, 10 if rho > 0.6 else 5)
                mass = adaptive._integrand(center[:, order].T[:, :, None], lower, nodes)
                flat = np.clip(np.sum(mass * weights, axis=1), 0.0, 1.0)
                np.testing.assert_array_equal(adaptive._conditional(center, residual), flat)

    def test_exact_conditional_grid_on_two_margins(self):
        center = np.array([[0.0, 0.0], [1.0, -0.5]])
        residual = np.array([[1.0, 0.5], [0.5, 1.0]])
        actual = adaptive._conditional(center, residual)
        for p, (a, b) in zip(actual, center):
            self.assertAlmostEqual(p, _joint(a, b, 0.5), delta=2e-4)

    def test_invalid_inputs_and_overflow_cannot_supply_a_score(self):
        y = [[1.0] * 3, [-1.0] * 3]
        for kwargs in (
            dict(successors=[[0, 1], [1, 0]]),
            dict(card_seconds=[1, 1]),
            dict(pass_costs=[1, 2]),
            dict(successors=BOTH, card_seconds=[1, 1], pass_costs=[1, -2]),
            dict(calibration=dict(active=True, bias_z=[0.1] * 3, scale=[1e307] * 3)),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                adaptive.search(X, y, X, **kwargs)

    def test_priced_policy_cannot_exceed_fixed_pair_by_roundoff(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(2, 2))
        y = rng.normal(size=(2, 3)) * 0.3
        q = rng.normal(size=(2, 2))
        rows = adaptive.search(x, y, q, successors=BOTH, card_seconds=[10, 1])
        for row in rows:
            self.assertLessEqual(row["one"], row["pass_probability"])
            self.assertLessEqual(row["pass_probability"], row["two"])

    def test_representable_rare_events_do_not_disappear_between_draws(self):
        for level in (-0.18, -0.30):
            with self.subTest(level=level):
                y = [[level] * 3] * 2
                q = [[-1.0]]
                expected = math.prod(ndtr(_margins(-1, level)[0]))
                self.assertEqual(legacy.search(X, y, q, draws=128)[0]["one"], 0)
                row = adaptive.search(X, y, q)[0]
                self.assertGreater(row["one"], 0)
                self.assertAlmostEqual(row["one"], expected, delta=min(TOL, expected * 0.05))
                self.assertEqual(row["one"], row["two"])

    def test_fixed_pair_against_integrated_bivariate_probabilities(self):
        level = -0.05
        y = [[level] * 3] * 2
        for a, b in ((-0.1, 0.7), (0.0, 1.4), (0.2, 0.3)):
            with self.subTest(pair=(a, b)):
                rows = adaptive.search(X, y, [[a], [b]], successors=BOTH, calibration=STATE)
                for state, scores in ((STATE, rows), (None, [row["raw_gp"] for row in rows])):
                    marginal, union = _pair(a, b, level, state)
                    self.assertAlmostEqual(scores[0]["two"], scores[1]["two"], delta=1e-12)
                    for row in scores:
                        self.assertAlmostEqual(row["one"], marginal[row["index"]], delta=TOL)
                        self.assertAlmostEqual(row["two"], union, delta=TOL)

    def test_fixed_events_ignore_path_budget_and_respect_one_way_mask(self):
        y = [[0.3] * 3] * 2
        mask = [[False, True], [False, False]]
        pairs = []
        for seed, draws in ((7, 1), (19, 128)):
            rows = adaptive.search(X, y, [[-1.0], [1.0]], seed=seed, draws=draws, successors=mask)
            a, b = sorted(rows, key=lambda row: row["index"])
            self.assertLess(a["one"], a["two"])
            self.assertEqual(b["one"], b["two"])
            pairs.append((a["one"], a["two"], b["one"]))
        self.assertEqual(pairs[0], pairs[1])

    def test_correlated_three_task_orthant_has_closed_form(self):
        for v in VECTORS:
            with self.subTest(vector=v):
                row = adaptive.search(X, [v, [-a for a in v]], [[50.0]])[0]
                self.assertAlmostEqual(row["one"], _centered(v), delta=TOL)

    def test_six_correlated_margins_against_one_factor_integral(self):
        # Two candidates at identical coordinates share latent task values
        # but have independent observation noise. Given the common N(0,1)
        # factor w, each task is a bivariate pair with correlation .05/.06.
        # For equal thresholds use Phi2(z,z;rho) = Phi(z) - 2 T(z,1/sqrt(11)).
        def density(w, v):
            z = [a * w / math.sqrt(0.03) for a in v]
            both = math.prod(ndtr(x) - 2 * owens_t(x, 1 / math.sqrt(11)) for x in z)
            return both * math.exp(-(w**2) / 2) / math.sqrt(2 * math.pi)

        for v in VECTORS:
            with self.subTest(vector=v):
                both, _ = quad(density, -math.inf, math.inf, args=(v,), epsabs=1e-12, epsrel=1e-12)
                union = 2 * _centered(v) - both
                rows = adaptive.search(X, [v, [-a for a in v]], [[50.0], [50.0]])
                for row in rows:
                    self.assertAlmostEqual(row["two"], union, delta=TOL)

    def test_efficiency_can_stop_after_a_miss_and_charges_the_winner_once(self):
        # Two independent candidates with identical probabilities. After
        # missing the cheap one, the expensive successor only lowers the rate.
        rows = adaptive.search(
            X,
            [[0.0] * 3] * 2,
            [[-50.0], [50.0]],
            successors=BOTH,
            card_seconds=[1, 4],
            pass_costs=[2, 2],
            calibration=STATE,
        )
        self.assertEqual([r["index"] for r in rows], [0, 1])
        for state, scores in ((STATE, rows), (None, [row["raw_gp"] for row in rows])):
            p = math.prod(ndtr(_margins(50, 0, state)[0]))
            for row in scores:
                i = row["index"]
                continuation = 0 if i == 0 else 1 - p
                passed = p + continuation * p
                expected = [1, 4][i] + continuation + 2 * passed
                self.assertAlmostEqual(row["two"], p * (2 - p), delta=TOL)
                self.assertAlmostEqual(row["continuation_probability"], continuation, delta=TOL)
                self.assertAlmostEqual(row["pass_probability"], passed, delta=TOL)
                self.assertAlmostEqual(row["expected_card_seconds"], expected, delta=TOL)
                self.assertAlmostEqual(row[legacy.EFFICIENCY], passed / expected, delta=TOL)

    def test_calibration_reordering_and_unreachable_candidate(self):
        y = [[-0.1, 0.15, 0.07], [0.04, 0.02, -0.2]]
        q = [[-0.1], [0.3], [0.7], [1.4]]

        def score(ids, priced):
            mask = [[i != j and max(i, j) < 3 for j in ids] for i in ids]
            costs = [1 + i for i in ids] if priced else None
            result = adaptive.search(
                X, y, [q[i] for i in ids], successors=mask, card_seconds=costs, calibration=STATE
            )
            values = {}
            for result_row in result:
                i = ids[result_row["index"]]
                for source, row in (("corrected", result_row), ("raw", result_row["raw_gp"])):
                    self.assertLessEqual(row["one"], row["two"])
                    self.assertLessEqual(row["two"], 1)
                    if i == 3:
                        self.assertEqual(row["one"], row["two"])
                    fields = ["one", "two"]
                    if priced:
                        fields += [
                            "pass_probability",
                            "expected_card_seconds",
                            "continuation_probability",
                            legacy.EFFICIENCY,
                        ]
                    for key in fields:
                        values[i, source, key] = row[key]
            return values

        for priced in (False, True):
            ref = score([0, 1, 2], priced)
            for order in ([2, 0, 1], [3, 2, 1, 0]):
                current = score(order, priced)
                for key in ref:
                    self.assertAlmostEqual(current[key], ref[key], delta=1e-12)


if __name__ == "__main__":
    unittest.main()
