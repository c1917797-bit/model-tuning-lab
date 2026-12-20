"""Synthetic CPU controls. No runtime tensors or service results."""
import hashlib
import json
import math
import struct
import unittest

import scalar25 as s


def vector(*values):
    return list(values) + [0.] * (s.K - len(values))


def sample(values, observations, weights=None):
    weight = [1.] * s.K if weights is None else vector(*weights)
    return s.analyze(vector(*values), weight, observations)


class Oracle(unittest.TestCase):
    def test_rounding_order(self):
        # Four increments individually lost to FP32, together one ULP.
        out = sample([1., 2**-8] + [2**-25]*4, {"A": 1., "R": 1.+2**-7})
        ref = out["reference"]
        self.assertTrue(ref["fp64_exact"])
        self.assertEqual(ref["midpoint"], 1.+2**-8)
        self.assertEqual(ref["signed_distance"], 2**-23)
        self.assertEqual(ref["signed_distance_fp32_ulp"], 1.)
        self.assertEqual(ref["signed_distance_bf16_ulp"], 2**-16)
        self.assertEqual(out["nearest_labels"], ["R"])
        self.assertEqual(out["orders"]["forward"], "0x3f80")
        self.assertEqual(out["orders"]["reverse"], "0x3f81")
        self.assertTrue(out["all_observed_reproduced"])
        self.assertEqual(len(out["orders"]), 51)
        self.assertEqual(out["classification"], "all_observed_values_in_order_models")
        self.assertFalse(out["formal_performance"] or out["hardware_order_identified"]
                         or out["numerical_gate_passed"])
        json.dumps(out, allow_nan=False)

    def test_direct_rounding_avoids_fp64_double_round(self):
        # One tiny BF16 product places the exact result above a tie.
        out = sample([1., 2**-8, 2**-90], {"A": 1., "R": 1.+2**-7}, [1., 1., 2**-90])
        ref = out["reference"]
        self.assertFalse(ref["fp64_exact"])
        self.assertFalse(ref["tie"])
        self.assertEqual(ref["signed_distance"], 2**-180)
        self.assertEqual(ref["fp64"], ref["midpoint"])
        self.assertEqual(ref["nearest_bits"], "0x3f81")
        self.assertFalse(out["all_observed_reproduced"])
        self.assertEqual(out["classification"], "order_models_incomplete")

    def test_even_ties_both_signs_and_binade(self):
        for sign in (-1, 1):
            for start, expected in ((1., 1.), (1.+2**-7, 1.+2**-6), (2.-2**-7, 2.)):
                out = sample([sign*start, sign*2**-8],
                             {"low": sign*start, "high": sign*(start+2**-7)})
                ref = out["reference"]
                self.assertTrue(ref["tie"])
                self.assertEqual(ref["nearest_bf16"], sign*expected)
                self.assertEqual(ref["signed_distance"], 0.)
                self.assertEqual(ref["boundary_bf16"], sorted([sign*start, sign*(start+2**-7)]))

    def test_signed_zero_coverage(self):
        out = sample([1., -1.], {"A": 0., "R": -0.})
        self.assertEqual(out["observed"]["A"]["bits"], "0x0000")
        self.assertEqual(out["observed"]["R"]["bits"], "0x8000")
        self.assertEqual(out["nearest_labels"], ["A"])
        self.assertFalse(out["all_observed_reproduced"])

    def test_subnormal_and_tiny_products(self):
        for sign in (-1, 1):
            out = sample([sign*2**-133], {"A": 0., "R": sign*2**-133}, [0.5])
            self.assertTrue(out["reference"]["tie"])
            self.assertEqual(out["reference"]["nearest_bits"],
                             "0x8000" if sign < 0 else "0x0000")
        out = sample([2**-133], {"A": 0., "R": 2**-133}, [2**-133])
        self.assertEqual(out["reference"]["fp64"], 2**-266)

    def test_control_and_third_observation(self):
        out = sample([1.], {"A": 1., "R": 1.})
        self.assertEqual(out["classification"], "no_observed_split")
        self.assertTrue(out["all_observed_reproduced"])
        out = sample([1., 2**-8]+[2**-25]*4, {"A": 1., "R": 1.+2**-7, "other": 2.})
        self.assertFalse(out["all_observed_reproduced"])
        self.assertEqual(out["observed"]["other"]["matched_orders"], [])

    def test_invalid_inputs(self):
        base = vector(1.)
        obs = {"A": 1., "R": 1.+2**-7}
        for v in (math.inf, -math.inf, math.nan, True, 1.1, 1e-49, 2**128):
            with self.assertRaises((ValueError, struct.error)):
                s.analyze(base, base, dict(obs, other=v))
            with self.assertRaises((ValueError, struct.error)):
                s.analyze(base, vector(v), obs)
        for args in ((base[1:], base, obs), (base, [base], obs), (base, base, {"A": 1.}),
                     (base, base, {1: 1., "R": 2.}), (base, base, {"": 0., "R": 1.})):
            with self.assertRaises(ValueError):
                s.analyze(*args)
        with self.assertRaises(ValueError):
            s.analyze(vector(2**100), vector(2**100), obs)

    def test_cpu_abi_and_digest(self):
        import torch
        a = torch.zeros(s.K * 2, dtype=torch.bfloat16)[1::2]
        a[:3] = torch.tensor([1., -0., 2**-8], dtype=torch.bfloat16)
        w = torch.ones_like(a)
        before = a.clone()
        observations = {"A": a[0], "R": torch.tensor([1.+2**-7], dtype=torch.bfloat16)}
        out = s.analyze(a, w, observations)
        self.assertTrue(torch.equal(before, a))
        raw = struct.pack("<5120H", 0x3f80, 0x8000, 0x3b80, *([0] * (s.K-3)))
        self.assertEqual(out["norm_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(out["weight_sha256"], hashlib.sha256(b"\x80\x3f"*s.K).hexdigest())
        for bad in (a.float(), a.view(1, -1), a[1:]):
            with self.assertRaises(ValueError):
                s.analyze(bad, w, observations)
        for bad in (a.float()[0], a[:2]):
            with self.assertRaises(ValueError):
                s.analyze(a, w, dict(observations, other=bad))


if __name__ == "__main__":
    unittest.main()
