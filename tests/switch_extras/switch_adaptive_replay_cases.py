"""Replay a real decision prefix with synthetic clocks. No model or service is run."""

import sys
import unittest
from unittest.mock import patch

import numpy as np

import switch_joint_cases as fx

with patch.object(sys, "path", [str(fx.ROOT / "scripts"), *sys.path]):
    import switch_adaptive_gp as solver

rank = fx.rank
STOP = (2.0593966519830103, 3.560867441381263, 4.079936350949597)
CONTINUE = (2.01, 3.2, 4.0)


class AdaptiveReplay(unittest.TestCase):
    def setUp(self):
        f = self.f = fx.Decisions()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.case["space"] = {name: [value] for name, value in f.case["baseline"].items()}
        f.case["price"] = dict(prefill_tps=1000, decode_tps=250, setup_s=1, card_seconds=2000)
        f.policy.update(adaptive_gp=True, objective=rank.EFFICIENCY)
        self.configure([128, 192, 640, 1024, 4096])

    def configure(self, chunks):
        f = self.f
        f.case["space"]["prefill_chunk"] = list(chunks)
        f.space = fx.switch_space.enumerate_space(f.case)
        f.policy["case_sha256"] = fx.digest(f.case)

    def prefix(self, scales=(1.3, 1.12)):
        receipts = []
        for scale in scales:
            request = self.f.plan(receipts)["decision"]["request"]
            receipts.append(self.f.simulate(request, (scale, scale)))
        prior = self.f.plan(receipts)
        self.assertEqual(prior["decision"]["method"], "two")
        return receipts, prior

    def miss(self, prior, clocks):
        rec = self.f.simulate(prior["decision"]["request"])
        first, last, end = clocks
        for cell in rec["cells"]:
            for pair in cell["pairs"]:
                for arm in pair:
                    if arm["arm"] != "control":
                        for row in arm["requests"]:
                            row.update(first_ms=first, last_ms=last, end_ms=end)
        return rec

    def conditional(self, prior, replay, *, state=None):
        """Schur complement at the actual observation, without refitting task covariance."""
        f = self.f
        x = [rank.encode(f.case, r["treatment"], f.profile) for r in prior["requests"]]
        y = [r["margins"] for r in prior["observations"]]
        first = prior["decision"]["request"]["treatment"]
        second = replay["decision"]["ranking"][0]["settings"]
        q = [rank.encode(f.case, c, f.profile) for c in (first, second)]
        mean, cov = solver._posterior(np.array(x), np.array(y), np.array(q))
        if state is not None:
            mean += np.sqrt(cov.diagonal()).reshape(2, 3) * state["bias_z"]
            scale = np.tile(state["scale"], 2)
            cov *= np.outer(scale, scale)
        current = replay["observations"][-1]
        self.assertFalse(current["screening_pass"] or current["hard_failures"])
        link = cov[:3, 3:]
        beta = np.linalg.solve(cov[:3, :3], link)
        center = mean[1] + (current["margins"] - mean[0]) @ beta
        residual = cov[3:, 3:] - link.T @ beta
        return solver._orthant(center, residual)

    def test_refitting_on_the_miss_used_to_reverse_the_stop(self):
        receipts, prior = self.prefix()
        first = prior["decision"]["ranking"][0]
        self.assertEqual(first["settings"]["prefill_chunk"], 4096)
        result = self.f.plan([*receipts, self.miss(prior, STOP)])
        step = result["decision"]
        next_trial = step["ranking"][0]
        self.assertEqual(next_trial["settings"]["prefill_chunk"], 640)
        self.assertEqual(step["screen_budget"]["screen_charges_ns"], [344576000000] * 3)
        self.assertEqual(step["continuation_floor"], first[rank.EFFICIENCY])
        self.assertEqual(step["conditional_on_step"], prior["decision"]["request"]["step"])
        probability = self.conditional(prior, result)
        self.assertAlmostEqual(probability, 0.0982053471, places=9)
        threshold = next_trial["card_seconds"] * first[rank.EFFICIENCY]
        # Refitting after this miss put P(pass) at 0.12838863 instead.
        self.assertLess(probability, threshold)
        self.assertLess(threshold, 0.12838863)
        self.assertAlmostEqual(next_trial["one"], probability, places=9)
        self.assertEqual(step["action"], "efficiency_stop")
        self.assertNotIn("request", step)

    def test_profitable_continuation_and_untrusted_fields_on_both_branches(self):
        receipts, prior = self.prefix()
        for clocks, action, fake in ((CONTINUE, "screen", 10), (STOP, "efficiency_stop", 0)):
            with self.subTest(clocks=clocks):
                rec = self.miss(prior, clocks)
                plain = self.f.plan([*receipts, rec])
                step = plain["decision"]
                self.assertEqual(step["action"], action)
                self.assertEqual("request" in step, action == "screen")
                score = step["ranking"][0]
                self.assertEqual(score["one"], score["two"])
                self.assertAlmostEqual(score["one"], self.conditional(prior, plain), places=9)
                self.assertEqual(score["continuation_value"] > 0, action == "screen")
                rec.update(
                    continuation_floor=fake,
                    task_covariance=[[fake] * 3] * 3,
                    adaptive_gp=False,
                    gp_calibration={"active": True, "bias_z": [fake] * 3},
                )
                self.assertEqual(self.f.plan([*receipts, rec])["decision"], step)
                rec["request_sha256"] = fx.digest("other forecast")
                with self.assertRaises(ValueError):
                    self.f.plan([*receipts, rec])

    def test_paid_warmup_overrun_still_blocks_a_profitable_branch(self):
        receipts, prior = self.prefix()
        rec = self.miss(prior, CONTINUE)
        regular = self.f.plan([*receipts, rec])
        self.assertEqual(regular["decision"]["action"], "screen")
        # A long unscored warm-up raises the cost without changing the GP labels.
        pair = rec["cells"][0]["pairs"][0]
        warmup = next(arm for arm in pair if arm["arm"] != "control")
        warmup["requests"][0]["end_ms"] = 600_000
        overrun = self.f.plan([*receipts, rec])
        for result in (regular, overrun):
            self.assertFalse(result["observations"][-1]["hard_failures"])
        self.assertEqual(
            regular["observations"][-1]["margins"], overrun["observations"][-1]["margins"]
        )
        self.assertEqual(overrun["decision"]["action"], "budget_review")
        self.assertNotIn("request", overrun["decision"])

    def test_probability_objective_and_longer_horizon_still_refit(self):
        for efficient in (False, True):
            f = self.f
            with self.subTest(efficient=efficient):
                if efficient:
                    f.policy.update(budget=5, objective=rank.EFFICIENCY)
                    self.configure([128, 192, 640, 1024, 3072, 4096])
                else:
                    f.policy.pop("objective")
                receipts, prior = self.prefix()
                result = f.plan([*receipts, self.miss(prior, STOP)])
                step = result["decision"]
                self.assertEqual(step["method"], "two" if efficient else "one")
                self.assertNotIn("continuation_floor", step)
                self.assertNotIn("conditional_on_step", step)
                best = step["ranking"][0]
                x = [rank.encode(f.case, r["treatment"], f.profile) for r in result["requests"]]
                y = [r["margins"] for r in result["observations"]]
                q = [rank.encode(f.case, best["settings"], f.profile)]
                refit = solver.search(x, y, q)[0]["one"]
                self.assertAlmostEqual(best["one"], refit, places=9)
                if not efficient:
                    self.assertAlmostEqual(refit, 0.1283886308, places=9)

    def test_calibrated_branch_keeps_the_forecast_frozen_before_the_last_miss(self):
        f = self.f
        f.policy.update(budget=9, gp_calibration=True)
        f.case["price"]["card_seconds"] = 5000
        self.configure(range(128, 1281, 128))
        receipts, prior = self.prefix((1.01, 1.25, 1.02, 1.24, 1.03, 1.23, 1.04))
        state = prior["decision"]["gp_calibration"]
        self.assertTrue(state["active"])
        result = f.plan([*receipts, self.miss(prior, CONTINUE)])
        step = result["decision"]
        self.assertEqual(step["method"], "one")
        self.assertNotEqual(state, rank.gp.fit(result["gp_calibration"]["trials"]))
        self.assertEqual(step["gp_calibration"], state)
        best = step["ranking"][0]
        self.assertAlmostEqual(best["raw_gp"]["one"], self.conditional(prior, result), places=9)
        self.assertAlmostEqual(best["one"], self.conditional(prior, result, state=state), places=9)

    def test_shadow_only_calibration_keeps_both_the_cold_start_and_last_request(self):
        f = self.f
        initial = f.plan()["decision"]
        self.assertEqual(initial["method"], "profile_seed")
        receipts, prior = self.prefix()
        self.assertEqual(receipts[0]["request_sha256"], fx.digest(initial["request"]))
        receipts.append(self.miss(prior, CONTINUE))
        regular = f.plan(receipts)
        self.assertEqual(regular["decision"]["action"], "screen")
        receipts.append(f.simulate(regular["decision"]["request"], (1.1, 1.1)))
        final = f.plan(receipts)
        audited = rank.plan(
            f.case, f.space, f.profile, f.policy, receipts, root=f.root, calibration_audit=True
        )
        self.assertEqual(final["requests"], audited["requests"])
        self.assertEqual(final["decision"], audited["decision"])
        self.assertEqual(audited["gp_calibration"]["cold_start"], 2)
        raw = audited["gp_calibration"]["trials"][-1]["raw"]
        self.assertAlmostEqual(raw["one"], self.conditional(prior, regular), places=9)


if __name__ == "__main__":
    unittest.main()
