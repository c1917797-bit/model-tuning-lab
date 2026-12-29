"""Counterexamples for prefix-only GP calibration using local synthetic receipts."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_joint_cases as fixtures
    import switch_joint_rank as rank
    import switch_planner as planner
    from switch_trial import digest
finally:
    sys.path.pop(0)


class RollingCalibration(unittest.TestCase):
    def setUp(self):
        self.f = fixtures.Decisions()
        self.addCleanup(self.f.doCleanups)
        self.f.setUp()
        self.f.policy["budget"] = 9

    def test_overconfident_nearby_candidate_and_masked_cost_policy(self):
        # Two similar layouts both passed. The unadjusted GP assigns all
        # 128 draws to passing, even after repeated large prediction misses.
        args = ([[0], [0.001]], [[0.5] * 3] * 2, [[0.002], [0.003]])
        options = dict(successors=[[False, True], [False, False]], card_seconds=[10, 20])
        raw = planner.search(*args, **options)
        self.assertEqual(raw[0]["one"], 1.0)
        state = rank.gp.fit([dict(z=[-5, 0, 0])] * 5)
        adjusted = planner.search(*args, **options, calibration=state)
        by_idx = {s["index"]: s for s in adjusted}
        a, b = by_idx[0], by_idx[1]
        self.assertEqual(a["raw_gp"]["one"], 1.0)
        self.assertLess(a["one"], 0.9)
        self.assertGreater(a["sd"][0], a["raw_gp"]["sd"][0])
        self.assertLess(a["task_pass_probability"][0], a["raw_gp"]["task_pass_probability"][0])
        self.assertGreater(a["two"], a["one"])
        self.assertEqual(b["one"], b["two"])
        self.assertEqual(b["expected_card_seconds"], 20)
        for result in adjusted:
            self.assertAlmostEqual(
                result[planner.EFFICIENCY],
                result["pass_probability"] / result["expected_card_seconds"],
            )

    def prefix(self, n, *, enabled=True):
        f = self.f
        if enabled:
            f.policy["gp_calibration"] = True
        receipts = []
        for j in range(n):
            step = f.plan(receipts)["decision"]
            scale = 0.7 if j % 2 == 0 else 1.35
            receipts.append(f.simulate(step["request"], (scale, scale)))
        return receipts

    def test_frozen_predictions_and_uncertainty_require_five_prior_misses(self):
        f = self.f
        receipts = self.prefix(7)
        short = f.plan(receipts[:-1])
        self.assertFalse(short["decision"]["gp_calibration"]["active"])
        result = f.plan(receipts)
        self.assertEqual(result["gp_calibration"]["residuals"], 5)
        self.assertEqual(result["gp_calibration"]["evaluated"], 0)
        self.assertIsNone(result["gp_calibration"]["calibrated"])
        step = result["decision"]
        self.assertTrue(step["gp_calibration"]["active"])
        self.assertIn("gp_forecast_sha256", step["request"])
        a = f.plan(receipts + [f.simulate(step["request"], (0.7, 0.7))])
        b = f.plan(receipts + [f.simulate(step["request"], (1.3, 1.3))])
        first = a["gp_calibration"]
        self.assertEqual(first["evaluated"], 1)
        for method in ("raw", "calibrated"):
            prediction = first["trials"][-1][method]
            self.assertEqual(prediction, b["gp_calibration"]["trials"][-1][method])
            self.assertAlmostEqual(first[method]["joint_brier"], (1 - prediction["one"]) ** 2)
            self.assertAlmostEqual(
                b["gp_calibration"][method]["joint_brier"], prediction["one"] ** 2
            )
        self.assertEqual(a["decision"]["method"], "one")
        for result in a["decision"]["ranking"]:
            self.assertEqual(result["two"], result["one"])
            self.assertEqual(result["raw_gp"]["two"], result["raw_gp"]["one"])

    def test_audit_legacy_history_keeps_original_schedule_and_excludes_quality_failures(self):
        f = self.f
        receipts = self.prefix(8, enabled=False)
        original = f.plan(receipts)
        self.assertNotIn("gp_calibration", original)

        def audit(history):
            return rank.plan(
                f.case, f.space, f.profile, f.policy, history, root=f.root, calibration_audit=True
            )

        audited = audit(receipts)
        self.assertEqual(original["requests"], audited["requests"])
        self.assertEqual(original["decision"], audited["decision"])
        self.assertEqual(audited["gp_calibration"]["evaluated"], 1)
        invalid = deepcopy(receipts)
        invalid[-1]["cells"][0]["pairs"][1][0]["requests"][0]["answer_sha256"] = digest("bad")
        failed = audit(invalid)
        self.assertEqual(failed["decision"]["action"], "quality_review")
        self.assertEqual(failed["gp_calibration"]["evaluated"], 0)
        self.assertEqual(failed["gp_calibration"]["residuals"], 5)

    def test_untrusted_parameter_or_prediction_cannot_override_a_verified_prefix(self):
        self.f.policy["gp_calibration"] = {"scale": [0.01] * 3}
        with self.assertRaises(ValueError):
            self.f.plan()
        with self.assertRaisesRegex(ValueError, "verified joint prefix"):
            planner.plan({"gp": {"calibration": {"active": True}}})
        receipts = self.prefix(3)
        receipts[-1]["request_sha256"] = digest("different forecast")
        with self.assertRaises(ValueError):
            self.f.plan(receipts)

    def test_empty_prefix_and_failed_initial_quality_have_no_prediction(self):
        f = self.f
        f.policy["gp_calibration"] = True
        initial = f.plan()
        self.assertEqual(initial["gp_calibration"]["status"], "insufficient_history")
        self.assertFalse(initial["gp_calibration"]["ready_for_next_prediction"])
        self.assertIsNone(initial["gp_calibration"]["raw"])
        self.assertFalse(initial["decision"]["gp_calibration"]["active"])
        request = initial["decision"]["request"]
        self.assertNotIn("gp_forecast_sha256", request)
        first = f.simulate(request)
        first["cells"][0]["pairs"][0][0]["requests"][0]["answer_sha256"] = digest("bad")
        result = f.plan([first])
        self.assertEqual(result["decision"]["action"], "quality_review")
        self.assertEqual(result["gp_calibration"]["excluded"], 1)
        self.assertEqual(result["gp_calibration"]["residuals"], 0)
        self.assertIsNone(result["gp_calibration"]["calibrated"])

    def test_calibrated_efficiency_never_crosses_the_price_limit(self):
        f = self.f
        f.case["price"] = dict(prefill_tps=1000, decode_tps=250, setup_s=1, card_seconds=5000)
        f.policy.update(
            gp_calibration=True, objective=planner.EFFICIENCY, case_sha256=digest(f.case)
        )
        history = []
        for i in range(7):
            step = f.plan(history)["decision"]
            scale = 1.01 if i % 2 else 1.5
            history.append(f.simulate(step["request"], (scale, scale)))
        step = f.plan(history)["decision"]
        self.assertTrue(step["gp_calibration"]["active"])
        self.assertEqual(step["method"], "two")
        for result in step["ranking"]:
            self.assertLessEqual(result["expected_total_card_seconds"], 5000)
            self.assertAlmostEqual(
                result[planner.EFFICIENCY],
                result["pass_probability"] / result["expected_card_seconds"],
            )
            self.assertIn(planner.EFFICIENCY, result["raw_gp"])
