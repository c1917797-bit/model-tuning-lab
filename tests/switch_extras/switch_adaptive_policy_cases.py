"""Offline policy routing, calibration and receipt replay on synthetic joint screens."""

from contextlib import redirect_stdout
from io import StringIO
import sys
import unittest
from unittest.mock import patch

import switch_budget_cases as priced
import switch_joint_cases as fx

digest, joint, rank = fx.digest, fx.joint, fx.rank


class AdaptivePolicy(unittest.TestCase):
    def setUp(self):
        paths = patch.object(sys, "path", [str(fx.ROOT / "scripts"), *sys.path])
        paths.start()
        self.addCleanup(paths.stop)
        f = self.f = fx.Decisions()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.case["evidence"] = {}
        f.case["space"] = {name: [value] for name, value in f.case["baseline"].items()}
        f.case["space"]["prefill_chunk"] = list(range(128, 1281, 128))
        f.space = fx.switch_space.enumerate_space(f.case)
        f.policy["case_sha256"] = digest(f.case)
        joint.save(f.root / "case.json", f.case)

    def cli(self, *args):
        with redirect_stdout(StringIO()):
            joint.main(
                [
                    "plan",
                    str(self.f.root / "case.json"),
                    str(joint.EXAMPLES / "communication"),
                    *map(str, args),
                ]
            )

    def test_absence_preserves_original_policy_and_never_imports_solver(self):
        f = self.f
        self.assertNotIn("adaptive_gp", f.policy)
        trial = priced.BudgetCases()
        trial.setUp()
        with patch.dict(sys.modules, {"switch_adaptive_gp": None}):
            path = f.root / "legacy"
            self.cli("--out", path)
            self.assertNotIn("adaptive_gp", joint.load(path / "policy.json"))
            self.assertNotIn("switch_adaptive_gp", joint.load(path / "report.json")["scripts"])
            original = trial.select()
            self.assertNotIn("adaptive_gp", original)
            self.assertEqual(original["request"]["policy_sha256"], digest(trial.policy))
            trial.policy["adaptive_gp"] = False
            disabled = trial.select()
            self.assertEqual(original["ranking"], disabled["ranking"])
            self.assertEqual(
                disabled["request"], dict(original["request"], policy_sha256=digest(trial.policy))
            )

    def test_invalid_flags_fail_even_before_forecasts_and_conflicts_are_explicit(self):
        f = self.f
        for value in (0, 1, None, "true", [], {"bias_z": [1] * 3}):
            with self.subTest(value=value):
                policy = dict(f.policy, adaptive_gp=value)
                with self.assertRaisesRegex(ValueError, "adaptive_gp"):
                    fx.evidence.validate_policy(f.case, f.profile, policy)
                with self.assertRaisesRegex(ValueError, "adaptive_gp"):
                    rank.select(f.case, {}, f.profile, policy, [])
        path = f.root / "disabled.json"
        joint.save(path, dict(f.policy, adaptive_gp=False))
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.cli("--policy", path, "--adaptive-gp", "--out", f.root / "invalid")

    def test_flag_and_frozen_policy_replay_same_forecast_but_old_receipts_do_not(self):
        f = self.f
        old = f.plan()["decision"]["request"]
        path = f.root / "policy.json"
        joint.save(path, f.policy)
        f.policy["adaptive_gp"] = True
        new = f.plan()["decision"]["request"]
        self.assertEqual(old["candidate"], new["candidate"])
        self.assertNotEqual(digest(old), digest(new))
        with self.assertRaises(ValueError):
            f.plan([f.simulate(old)])
        receipts, args = [], []
        for i in range(2):
            req = f.plan(receipts)["decision"]["request"]
            receipts.append(f.simulate(req, (1.05, 1.07)))
            receipt = f.root / f"stream-{i}.json"
            joint.save(receipt, receipts[-1])
            args.extend(["--receipt", receipt])
        dest = f.root / "plan"
        self.cli("--policy", path, "--adaptive-gp", *args, "--out", dest)
        report = joint.load(dest / "report.json")
        self.assertIs(report["adaptive_gp"], True)
        self.assertEqual(
            report["scripts"]["switch_adaptive_gp"], joint.script_id("switch_adaptive_gp.py")
        )
        self.assertEqual(joint.load(dest / "policy.json"), f.policy)
        self.assertEqual(joint.load(dest / "decision.json")["decision"]["method"], "two")
        self.cli("--policy", dest / "policy.json", *args, "--replay", dest)
        with self.assertRaises(ValueError):
            self.cli("--policy", path, *args, "--replay", dest)

    def test_rebase_preserves_explicit_solver_but_resets_measurements(self):
        f = self.f
        f.policy["adaptive_gp"] = True
        request = f.plan()["decision"]["request"]
        result = f.plan([f.simulate(request)])
        after = fx.switch_profile.analyze(joint.EXAMPLES / "compute", expected_ranks=4)
        future = joint.preview(f.case, f.policy, result, after, f.root, root=f.root)
        advisory = joint.load(f.root / "next-policy.json")
        self.assertIs(advisory["adaptive_gp"], True)
        self.assertEqual(future["observations"], [])
        self.assertEqual(future["decision"]["request"]["policy_sha256"], digest(advisory))

    def test_shadow_scores_are_paired_without_changing_verified_requests(self):
        f = self.f
        f.policy.update(adaptive_gp=True, budget=9)
        receipts = []
        for i in range(8):
            step = f.plan(receipts)["decision"]
            self.assertNotIn("gp_forecast_sha256", step["request"])
            scale = 1.15 if i % 2 else 0.75
            receipts.append(f.simulate(step["request"], (scale, scale)))
        regular = f.plan(receipts)
        audited = rank.plan(
            f.case, f.space, f.profile, f.policy, receipts, root=f.root, calibration_audit=True
        )
        self.assertEqual(audited["requests"], regular["requests"])
        self.assertEqual(audited["decision"], regular["decision"])
        report = audited["gp_calibration"]
        self.assertEqual(report["mode"], "shadow")
        self.assertEqual(report["evaluated"], 1)
        self.assertEqual(report["trials"][-1]["raw"]["one"], step["ranking"][0]["one"])
        self.assertIsNotNone(report["trials"][-1]["calibrated"])

    def test_opt_in_calibration_commits_both_predictions_before_observation(self):
        f = self.f
        f.policy.update(adaptive_gp=True, gp_calibration=True, budget=9)
        receipts = []
        for i in range(7):
            req = f.plan(receipts)["decision"]["request"]
            scale = 1.15 if i % 2 else 0.75
            receipts.append(f.simulate(req, (scale, scale)))
        step = f.plan(receipts)["decision"]
        state, best = step["gp_calibration"], step["ranking"][0]
        self.assertTrue(state["active"])
        req = step["request"]
        self.assertEqual(req["gp_forecast_sha256"], rank.gp.commitment(state, best))
        observed = f.plan(receipts + [f.simulate(req, (1.3, 1.3))])["gp_calibration"]
        self.assertEqual(observed["evaluated"], 1)
        trial = observed["trials"][-1]
        self.assertEqual(trial["raw"]["one"], best["raw_gp"]["one"])
        self.assertEqual(trial["calibrated"]["one"], best["one"])

    def test_last_draw_scans_all_marginals_in_bounded_batches(self):
        import switch_adaptive_gp as solver

        trial = priced.BudgetCases()
        trial.setUp()
        trial.policy.update(adaptive_gp=True, budget=3)
        with patch.object(solver, "search", wraps=solver.search) as calls:
            step = trial.select()
        self.assertEqual(step["method"], "one")
        sizes = [len(c.args[2]) for c in calls.call_args_list]
        self.assertGreater(len(sizes), 1)
        self.assertLessEqual(max(sizes), 12)
        self.assertEqual(sum(sizes), step["marginal_candidates"])
        self.assertLessEqual(len(step["ranking"]), 12)
        for call in calls.call_args_list:
            self.assertFalse(any(map(any, call.kwargs["successors"])))
        self.assertTrue(all(v["two"] == v["one"] for v in step["ranking"]))

    def test_efficiency_reserves_validation_and_one_nanosecond_removes_successor(self):
        trial = priced.BudgetCases()
        trial.setUp()
        trial.policy.update(adaptive_gp=True, objective=rank.EFFICIENCY)
        trial.case["price"]["card_seconds"] = 2000
        trial.case["rewrite_reserves_sha256"] = digest("test-only")
        for item in trial.items.values():
            item["rewrite_reserve"] = dict(total_ns=600 * 10**9)
        trial.rows[0]["screen_usage"] = dict(charged_ns=366_272_000_000)
        two = trial.select()
        self.assertEqual(two["method"], "two")
        self.assertEqual(two["rewrite_validation"]["total_ns"], 600 * 10**9)
        trial.rows[0]["screen_usage"]["charged_ns"] += 1
        one = trial.select()
        self.assertEqual(one["method"], "one")
        for row in one["ranking"]:
            self.assertEqual(row["continuation_probability"], 0)
            spend = row["card_seconds"] + 600 * row["one"]
            self.assertAlmostEqual(row["expected_card_seconds"], spend)
            self.assertAlmostEqual(row[rank.EFFICIENCY], row["one"] / spend)


if __name__ == "__main__":
    unittest.main()
