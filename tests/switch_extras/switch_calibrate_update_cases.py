"""Target-gain updates on private, deterministic protocol fixtures only."""

import json
import math
from decimal import Decimal
from itertools import product
import unittest
from unittest.mock import patch

import switch_joint_cases as joint
import switch_p0_cases as fixed

tune = fixed.tune


class TargetUpdate(unittest.TestCase):
    def test_roundoff_cannot_authorize_zero_margin(self):
        # 0.9508 - 1.96 * 0.48 - 0.01 = 0 for the exact conjugate update.
        prior = dict(posterior=0.9508, sd=0.8, route="review", evidence=[])
        row = dict(gain=0.9508, screening_pass=True, hard_failures=[])
        for offset in (0.0, -1e-12, 1e-12):
            with self.subTest(offset=offset):
                fit = tune.calibrate(row, prior, 0.6, 0.01 + offset)
                self.assertEqual(fit["route"], "review_candidate" if offset < 0 else "review")
                if offset == 0:
                    self.assertEqual(fit["net_lower"], 0)
        # Prior variance 1, x = 0.75. Posterior 1.206, sd 0.6.
        for scale in (1e-9, 1.0, 1e6):
            for delta in (0.0, -1e-12, 1e-12):
                with self.subTest(scale=scale, delta=delta):
                    fit = tune.transfer(
                        [], [0.75 * scale], [3.35 * scale], scale, (0.03 + delta) * scale
                    )
                    self.assertEqual(fit["route"], "canary" if delta < 0 else "review")
                    if delta == 0:
                        self.assertEqual(fit["net_lower"], 0)

    def test_decimal_reference_grid(self):
        for m, s, g, t, cost in product(
            [-0.9, -0.005, 0.0, 0.01, 0.5, 2.0],
            [0.01, 0.1, 0.25, 0.5, 1.0],
            [-0.75, 0.0, 0.1, 0.4, 1.5],
            [0.001, 0.01, 0.1, 0.25, 1.0, 10.0],
            [0.0, 0.01, 0.1],
        ):
            prior = dict(posterior=m, sd=s, route="review", evidence=[dict(id="prior")])
            row = dict(gain=g, screening_pass=True, hard_failures=[])
            fit = tune.calibrate(row, prior, t, cost)
            a, b, x, y, fee = map(Decimal, map(str, (m, s, g, t, cost)))
            mean = (a * y * y + x * b * b) / (y * y + b * b)
            sd = (b * y) / (y * y + b * b).sqrt()
            lower = mean - Decimal("1.96") * sd - fee
            for key, expected in (("posterior", mean), ("sd", sd), ("net_lower", lower)):
                self.assertAlmostEqual(fit[key], float(expected), delta=1e-12)
            self.assertEqual(fit["route"] == "review_candidate", g > cost and lower > 0)

    def fixture(self, cls=fixed.Decisions):
        test = cls()
        self.addCleanup(test.doCleanups)
        test.setUp()
        return test

    def assert_abstention(self, fit):
        self.assertEqual(fit["route"], "review")
        self.assertTrue(fit["reason"])
        for key in ("posterior", "sd", "net_lower"):
            self.assertIsNone(fit[key])
        json.dumps(fit, allow_nan=False)

    def test_exact_conjugate_update_and_single_charge(self):
        row = dict(gain=0.5, screening_pass=True, hard_failures=[])
        prior = dict(posterior=0.6, sd=math.sqrt(0.2), route="review", evidence=[dict(id="p")])
        # Precision 5 at mean 3/5 plus precision 4 at 1/2.
        fit = tune.calibrate(row, prior, 0.5, 0.06)
        self.assertAlmostEqual(fit["posterior"], 5 / 9)
        self.assertAlmostEqual(fit["sd"], 1 / 3)
        self.assertAlmostEqual(fit["net_lower"], 5 / 9 - 1.96 / 3 - 0.06)
        self.assertEqual(fit["route"], "review")
        self.assertEqual(fit["sources"], ["p"])
        # The cost is a decision threshold. A large prior cannot hide a local loss.
        strong = dict(prior, posterior=0.9, sd=0.05, route="probe")
        fresh = tune.calibrate(row, strong, 0.1, 0.1)
        self.assertAlmostEqual(fresh["posterior"], 0.82)
        self.assertEqual(fresh["route"], "review_candidate")
        for observation in (dict(row, screening_pass=False), dict(row, gain=0.1)):
            self.assertEqual(tune.calibrate(observation, strong, 0.1, 0.1)["route"], "review")
        cold = dict(posterior=None, sd=None, route="review", evidence=[])
        first = tune.calibrate(row, cold, 0.5, 0)
        self.assertIsNone(first["prior"])
        self.assertAlmostEqual(first["posterior"], 2 / 5)
        self.assertAlmostEqual(first["sd"], math.sqrt(1 / 5))

    def test_no_nonfinite_moments_or_revived_veto(self):
        memory = dict(posterior=0.9, sd=0.1, route="probe", evidence=[dict(id="legacy")])
        row = dict(gain=0.7, screening_pass=True, hard_failures=[])
        veto = tune.calibrate(row, dict(memory, route="avoid"), 0.1, 0)
        self.assertEqual(veto["route"], "avoid")
        self.assertIsNone(veto.get("posterior"))
        for field, value in (
            ("posterior", math.nan),
            ("posterior", math.inf),
            ("posterior", None),
            ("sd", 0.0),
            ("sd", -0.1),
            ("sd", math.nan),
            ("sd", 1e-200),
            ("sd", 1e200),
        ):
            with self.subTest(field=field, value=value):
                fit = tune.calibrate(row, dict(memory, **{field: value}), 0.1, 0)
                self.assert_abstention(fit)
                self.assertEqual(fit["sources"], ["legacy"])
        self.assert_abstention(tune.calibrate(dict(row, gain=1e308), memory, 0.1, 0))

    def test_extreme_noise_cannot_break_p0_or_joint_replay(self):
        f = self.fixture()
        j = self.fixture(joint.Decisions)
        for noise in (1e-200, 1e-155, 1e-10, 1e200):
            with self.subTest(mode="p0", noise=noise):
                f.case["noise"] = noise
                result = tune.plan(f.case, [f.record("chunk")], root=f.root)
                self.assert_abstention(result["observations"][0]["calibration"])
                self.assertEqual(result["remaining"], f.case["budget"] - 1)
                json.dumps(result, allow_nan=False)
            with self.subTest(mode="joint", noise=noise):
                j.policy["noise"] = noise
                rec = j.simulate(j.plan()["decision"]["request"])
                result = j.plan([rec])
                self.assert_abstention(result["observations"][0]["calibration"])
                self.assertEqual(result["decision"]["remaining"], j.policy["budget"] - 1)
                json.dumps(result, allow_nan=False)
        rec["cells"][0]["pairs"][0][0]["requests"][0]["answer_sha256"] = fixed.digest("bad")
        result = j.plan([rec])
        self.assertEqual(result["decision"]["action"], "quality_review")
        self.assertEqual(result["observations"][0]["calibration"]["route"], "avoid")

    def test_unstable_reviewed_history_is_not_a_cold_start(self):
        f = self.fixture()
        f.case["noise"] = 1e-10
        f.register(f.record("graph"), True)
        before = tune.plan(f.case, [], root=f.root)
        prior = next(r["memory"] for r in before["ranking"] if r["candidate"] == "graph")
        self.assertIn("unstable transfer fit", prior["reasons"])
        trial = tune.plan(f.case, [f.record("graph", 0.55)], root=f.root)["observations"][0]
        self.assertTrue(trial["screening_pass"])
        fit = trial["calibration"]
        self.assert_abstention(fit)
        self.assertEqual(fit["reason"], "unstable transfer fit")
        self.assertEqual(fit["sources"], [prior["evidence"][0]["id"]])

    def test_integer_noise_and_cost_do_not_bypass_the_reviewed_veto(self):
        f = self.fixture()
        f.register(f.record("graph"), True)
        # A JSON integer beyond int64 used to produce an unsupported NumPy object array.
        for value in (10**155, 1e155):
            f.case["noise"] = value
            trial = tune.plan(f.case, [f.record("graph", 0.55)], root=f.root)
            self.assert_abstention(trial["observations"][0]["calibration"])
            f.case["transfer_cost"] = {"graph": value}
            current = tune.plan(f.case, [], root=f.root)
            self.assertEqual(current["held"]["graph"]["route"], "avoid")
            f.case.pop("transfer_cost")
        for value in (10**25, 1e25):
            estimate = tune.transfer([], [1], [value], 1, value)
            self.assertEqual(estimate["posterior"], 0.5e25)
            self.assertEqual(estimate["route"], "review")
        for invalid in (10**400, True, "1.0", None):
            with self.assertRaises(ValueError):
                tune.transfer([], [1], [0.5], invalid, 0)

    def test_verified_gp_prefix_remains_usable_during_transfer_abstention(self):
        j = self.fixture(joint.Decisions)
        j.policy.update(noise=1e-200, gp_calibration=True)
        history = []
        for _ in range(3):
            history.append(j.simulate(j.plan(history)["decision"]["request"]))
        result = j.plan(history)
        self.assertEqual(result["gp_calibration"]["residuals"], 1)
        self.assertEqual(result["decision"]["remaining"], 1)
        for obs in result["observations"]:
            self.assertFalse(obs["hard_failures"])
            self.assert_abstention(obs["calibration"])
        json.dumps(result, allow_nan=False)

    def test_out_of_range_json_cost_is_rejected_before_learning(self):
        j = self.fixture(joint.Decisions)
        j.policy["cost"] = 10**400
        with self.assertRaises(ValueError):
            j.plan()
        f = self.fixture()
        f.case["transfer_cost"] = {"graph": 10**400}
        with self.assertRaises(ValueError):
            tune.plan(f.case, [], root=f.root)

    def test_rejected_receipt_cannot_reenter_gp_but_failure_stays_visible(self):
        f = self.fixture()
        f.register(f.record("chunk", 1.3), False)
        self.assertIn("chunk", tune.plan(f.case, [], root=f.root)["held"])
        rec = f.record("chunk")
        with patch.object(tune, "search", side_effect=AssertionError("trained on held receipt")):
            with self.assertRaisesRegex(ValueError, "held"):
                tune.plan(f.case, [rec, f.record("delta")], root=f.root)
        rec["rounds"][0][0]["requests"][0]["answer_sha256"] = fixed.digest("wrong output")
        result = tune.plan(f.case, [rec], root=f.root)
        self.assertEqual(result["next_action"], "quality_review")
        self.assertIn("chunk", result["held"])
        self.assertEqual(result["observations"][0]["calibration"]["route"], "avoid")
        self.assertIn("quality", result["observations"][0]["hard_failures"])


if __name__ == "__main__":
    unittest.main()
