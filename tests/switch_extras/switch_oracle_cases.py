"""Independent trivariate CDF reference for two nearby synthetic decisions."""

from math import pi
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import ndtr, ndtri, roots_legendre
from scipy.stats import qmc

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    from switch_adaptive_gp import search


def cdf3(m, cov):
    # Plackett's reduction formula, along a line from I to the target correlation.
    sd = np.sqrt(cov.diagonal())
    a, b, c = (np.asarray(m) / sd).T
    r = cov / np.outer(sd, sd)
    value = ndtr(a) * ndtr(b) * ndtr(c)
    nodes, weights = roots_legendre(12)
    for i, j, z, h, third in [(0, 1, a, b, c), (1, 2, b, c, a), (2, 0, c, a, b)]:
        k = 3 - i - j
        for t, w in zip((1 + nodes) / 2, weights / 2):
            s = t * r[i, j]
            v = 1 - s * s
            g = t * (r[k, i] - r[k, j] * s) / v
            f = t * (r[k, j] - r[k, i] * s) / v
            conditional = (third - g * z - f * h) / np.sqrt(1 - t * (r[k, i] * g + r[k, j] * f))
            density = np.exp(-(z * z - 2 * s * z * h + h * h) / (2 * v)) / (2 * pi * np.sqrt(v))
            value += w * r[i, j] * density * ndtr(conditional)
    return value


def oracle(x, y, q):
    # Fit the 3 observations separately, then draw from the full marginal.
    # Retain observed misses instead of using the solver's stratification.
    tasks = np.cov(y.T) + 0.05 * np.eye(3)

    def gram(u, v):
        return np.kron(np.exp(-0.5 * ((u - v.T) ** 2)), tasks)

    bridge = gram(x, q)
    w = np.linalg.solve(gram(x, x) + 0.01 * np.eye(9), bridge).T
    mean = w @ y.ravel()
    cov = gram(q, q) + 0.01 * np.eye(9) - w @ bridge
    out = []
    for seed in (87, 469):
        z = ndtri(qmc.Sobol(3, seed=seed).random_base2(16))
        row = []
        for i in range(3):
            a = slice(3 * i, 3 * i + 3)
            block = cov[a, a]
            p = cdf3(mean[a], block)
            delta = z @ np.linalg.cholesky(block).T
            miss = delta[(delta + mean[a] < 0).any(axis=1)]
            values = []
            for j in range(3):
                if i == j:
                    continue
                b = slice(3 * j, 3 * j + 3)
                beta = np.linalg.solve(block, cov[a, b])
                values.append(cdf3(mean[b] + miss @ beta, cov[b, b] - cov[b, a] @ beta))
            row.append(p + (1 - p) * np.maximum(*values).mean())
        out.append(row)
    return np.array(out)


class ReferenceDecision(unittest.TestCase):
    def test_refined_ranking_matches_both_independent_scrambles(self):
        x = np.array([[-1.0], [0.2], [1.0]])
        q = np.array([[-0.5], [0.55], [1.2]])
        for z, winner in ((0.0051, 2), (0.0052, 0)):
            with self.subTest(z=z):
                y = np.array([[0.08, -0.05, z], [0.0, 0.06, 0.02], [0.01, -0.02, 0.08]])
                reference = oracle(x, y, q)
                self.assertEqual(reference.argmax(axis=1).tolist(), [winner, winner])
                result = search(x, y, q, seed=53, draws=256, refinement=True)
                scores = {row["index"]: row["two"] for row in result}
                self.assertEqual(max(scores, key=scores.get), winner)
                gap = reference[:, 0] - reference[:, 2]
                self.assertLess(float(np.max(abs(gap - (scores[0] - scores[2])))), 1e-5)
