"""Numerically unusable fits must not override a rejection or recommend a probe."""

import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import switch_memory_cases as fixtures

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    import switch_memory as memory
    from switch_planner import transfer
finally:
    sys.path.pop(0)


class TransferNumerics(unittest.TestCase):
    def setUp(self):
        self.data = fixtures.MemoryTests()
        self.data.setUp()
        self.addCleanup(self.data.doCleanups)
        self.data.insert(1, 0.6)

    def test_exact_posterior_prior_and_cost(self):
        # Prior precision 1, each observation has precision 4.
        result = transfer([([1], 0.75)], [1], [0.5], 0.5, 0.06)
        self.assertAlmostEqual(result["prior"], 3 / 5)
        self.assertAlmostEqual(result["posterior"], 5 / 9)
        self.assertAlmostEqual(result["sd"], 1 / 3)
        self.assertAlmostEqual(result["net_lower"], 5 / 9 - 1.96 / 3 - 0.06)
        self.assertEqual(result["route"], "review")

    def test_unrepresentable_uncertainty_never_selects_an_experiment(self):
        for noise in (1e-200, 1e-13, 1e200):
            with self.subTest(noise=noise):
                rec = self.data.advice(noise=noise)
                self.assertEqual(rec["route"], "review")
                self.assertIsNone(rec["net_lower"])
                self.assertIsNone(rec["posterior"])
                self.assertIn("unstable transfer fit", rec["reasons"])
                self.assertEqual(len(rec["evidence"]), 1)
                json.dumps(rec, allow_nan=False)
        self.data.insert(2, 0, decision="rejected")
        self.assertEqual(self.data.advice(noise=1e-200)["route"], "avoid")

    def test_nonfinite_fit_cannot_pass_a_lower_bound_comparison(self):
        for k in ("prior", "posterior", "sd", "net_lower"):
            sample = dict(prior=0.8, posterior=0.8, sd=0.1, net_lower=0.5)
            sample[k] = float("nan")
            with self.subTest(k=k), patch.object(memory, "transfer", return_value=sample):
                rec = self.data.advice()
                self.assertEqual(rec["route"], "review")
                self.assertIsNone(rec["posterior"])
                json.dumps(rec, allow_nan=False)

    def test_invalid_inputs_fail_and_overflow_is_numerical_abstention(self):
        for args in (
            ([], [1], [], math.nan, 0),
            ([], [1], [], 0.1, math.inf),
            ([([1], math.nan)], [1], [], 0.1, 0),
            ([], [math.inf], [], 0.1, 0),
            ([], [1], [math.inf], 0.1, 0),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                transfer(*args)
        with self.assertRaises(FloatingPointError):
            transfer([([1e250], 0.2)], [1], [], 0.2, 0)
