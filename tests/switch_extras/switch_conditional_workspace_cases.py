"""Bitwise comparison with the pre-workspace conditional integral. CPU only."""

from functools import lru_cache
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import ndtr, ndtri, roots_legendre

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_adaptive_gp as gp


@lru_cache(maxsize=12)
def _old_grid(dim, n):
    x, w = roots_legendre(n)
    t = (1 + x) / 2
    u, weight = t * t * (3 - 2 * t), 3 * t * (1 - t) * w
    if dim == 1:
        return u[None, :], weight
    return np.array([np.repeat(u, n), np.tile(u, n)]), np.kron(weight, weight)


def _old_conditional(center, residual, *, refinement=False):
    """Original broadcast arithmetic with independent nodes, latent arrays and reduction."""
    sd = np.sqrt(residual.diagonal())
    off = residual - np.diag(residual.diagonal())
    if not np.any(off):
        return ndtr(center / sd).prod(axis=1)
    order = np.argsort(center.mean(axis=0) / sd, kind="stable")
    lower = np.linalg.cholesky(residual[np.ix_(order, order)])
    rho = np.max(np.abs(off / np.outer(sd, sd)))
    n = (10 if rho > 0.6 else 5) + 2 * refinement
    nodes, weights = _old_grid(len(sd) - 1, n)
    if len(sd) == 3:
        nodes = (nodes[0, ::n, None], nodes[1, None, :n])
    result = np.empty(len(center))
    for start in range(0, len(center), 1024):
        rows = center[start : start + 1024, order].T[:, :, None]
        if len(sd) == 3:
            rows = rows[..., None]
        mass = 1.0
        latent = []
        for i, offset in enumerate(rows):
            loc = offset + sum(lower[i, j] * z for j, z in enumerate(latent))
            p = ndtr(loc / lower[i, i])
            mass = mass * p
            if i < len(nodes):
                latent.append(-ndtri(np.maximum(p * nodes[i], np.finfo(float).tiny)))
        mass = mass.reshape(rows.shape[1], -1)
        result[start : start + 1024] = np.sum(mass * weights, axis=1)
    return np.clip(result, 0.0, 1.0)


def _bits(array):
    return np.ascontiguousarray(array).view(np.uint64)


def _search(count, *, refinement=False, calibrated=False, draws=128):
    # Price every directed pair of distinct options, including terminal costs.
    q = [[i / count, (i % 3) / 4] for i in range(count)]
    return gp.search(
        [[0.0, 0.0], [1.0, 0.5]],
        [[-0.15, -0.15, 1 / 1.15 - 1], [-0.02, -0.02, 1 / 1.02 - 1]],
        q,
        draws=draws,
        successors=[[i != j for j in range(count)] for i in range(count)],
        card_seconds=[344.576] * count,
        pass_costs=[600 + i for i in range(count)],
        calibration=(
            dict(active=True, bias_z=[0.1, -0.3, 0.2], scale=[1.0, 1.4, 1.2])
            if calibrated
            else None
        ),
        refinement=refinement,
    )


class ConditionalWorkspace(unittest.TestCase):
    def check(self, center, residual, refinement=False):
        center.setflags(write=False)
        residual.setflags(write=False)
        expected = _old_conditional(center, residual, refinement=refinement)
        observed = gp._conditional(center, residual, refinement=refinement)
        np.testing.assert_array_equal(_bits(observed), _bits(expected))

    def test_orders_and_tail_blocks_are_bitwise_equal(self):
        rng = np.random.default_rng(42)
        for rho, refinement, n, size in (
            (0.6, False, 5, 1024),
            (-0.4, True, 7, 1025),
            (0.600000001, False, 10, 2049),
            (0.999999, True, 12, 3071),
        ):
            with self.subTest(n=n, size=size):
                residual = np.full((3, 3), rho)
                np.fill_diagonal(residual, 1.0)
                center = rng.normal(size=(size, 6))[:, ::-2]
                nodes, weights = gp._grid(2, n)
                before = nodes.tobytes(), weights.tobytes()
                with patch.object(gp, "_grid", wraps=gp._grid) as grid:
                    self.check(center, residual, refinement)
                grid.assert_called_once_with(2, n)
                self.assertEqual(before, (nodes.tobytes(), weights.tobytes()))

    def test_signed_zeros_subnormal_tails_and_reordered_tasks(self):
        tiny = np.nextafter(0.0, 1.0)
        inputs = np.array(
            [[0, -0.0, 0], [tiny, -tiny, -0.0], [-40, 35, -0.0], [37, -2, 1], [1e6, -1e6, 8]]
        )
        for rho in (-0.9, 0.125):
            residual = np.array([[1.0, rho, -0.0], [rho, 1.0, 0.1], [-0.0, 0.1, 0.5]])
            for refine in (False, True):
                self.check(inputs[:1], residual, refine)
                self.check(inputs[::-1], residual, refine)
                self.check(inputs[:, ::-1], residual[::-1, ::-1], refine)

    def test_lower_dimensional_and_independent_cases(self):
        rng = np.random.default_rng(123)
        for m in (1, 2, 3):
            center = rng.normal(size=(37, m))
            self.check(center, np.eye(m))
            if m == 2:
                self.check(center, np.array([[1, 0.14], [0.14, 0.2]]), True)

    def test_entire_scored_graph_including_calibrated_forecasts(self):
        for refinement in (False, True):
            kwargs = dict(refinement=refinement, calibrated=True, draws=13)
            with patch.object(gp, "_conditional", _old_conditional):
                old = _search(5, **kwargs)
            self.assertEqual(json.dumps(_search(5, **kwargs)), json.dumps(old))


def measure():
    """Optional alternating local diagnostic. Never use timing as a correctness gate."""
    current = gp._conditional
    samples = {"old": [], "new": []}
    expected = None
    for order in ("old new", "new old", "old new", "new old"):
        for name in order.split():
            with patch.object(gp, "_conditional", current if name == "new" else _old_conditional):
                start = perf_counter()
                result = _search(13)
                elapsed = perf_counter() - start
            text = json.dumps(result, allow_nan=False)
            if expected is not None and text != expected:
                raise AssertionError("different full-graph scores")
            expected = text
            samples[name].append(elapsed)
    return {name: median(times) for name, times in samples.items()}


def workspace():
    """Report traced peak bytes separately from the warm CPU measurements."""
    import tracemalloc

    center = np.random.default_rng(42).normal(size=(3072, 3))
    for n, rho in ((5, 0.2), (7, 0.2), (10, 0.82), (12, 0.82)):
        residual = np.full((3, 3), rho)
        np.fill_diagonal(residual, 1)
        ref = n in (7, 12)
        expected = _old_conditional(center, residual, refinement=ref)
        result = gp._conditional(center, residual, refinement=ref)
        np.testing.assert_array_equal(_bits(result), _bits(expected))
        for fn in (_old_conditional, gp._conditional):
            tracemalloc.start()
            try:
                fn(center, residual, refinement=ref)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            times = []
            for _ in range(7):
                start = perf_counter()
                fn(center, residual, refinement=ref)
                times.append(perf_counter() - start)
            print(dict(n=n, version=fn.__name__, peak_bytes=peak, median_seconds=median(times)))


if __name__ == "__main__":
    if sys.argv[1:] == ["--measure"]:
        print(measure())
    elif sys.argv[1:] == ["--workspace"]:
        workspace()
    else:
        unittest.main()
