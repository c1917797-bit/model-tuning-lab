"""Screening, gain review and control changes on synthetic CPU streams only."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import switch_joint_cases as fixtures
import switch_target_noise_cases as noise

digest, joint, rank = fixtures.digest, fixtures.joint, fixtures.rank


class ReviewBaseline(unittest.TestCase):
    def setUp(self):
        f = self.f = fixtures.Decisions()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.case["price"] = dict(prefill_tps=1000, decode_tps=250, setup_s=1, card_seconds=100000)
        f.policy["case_sha256"] = digest(f.case)
        self.control = deepcopy(f.case["baseline"])

    def preview(self, result):
        f = self.f
        after = dict(f.profile, evidence_sha256=digest(["after", result["requests"][-1]]))
        return joint.preview(f.case, f.policy, result, after, f.root, root=f.root)

    def unchanged(self, result):
        self.assertTrue(self.preview(result) is None, "unqualified control preview")
        self.assertFalse(list(self.f.root.glob("next-*.json")))
        self.assertEqual(self.f.case["baseline"], self.control)
        self.assertEqual(result["decision"]["request"]["control"], self.control)

    def pair(self, first_scale, control, treatment):
        f = self.f
        first = f.simulate(f.plan()["decision"]["request"], (first_scale,) * 2)
        second = f.simulate(f.plan([first])["decision"]["request"])
        for cell in second["cells"]:
            for i, arms in enumerate(cell["pairs"][1:]):
                for arm in arms:
                    d = (control if arm["arm"] == "control" else treatment)[i]
                    for request in arm["requests"]:
                        request.update(first_ms=d / 3, last_ms=2 * d / 3, end_ms=d)
        result = f.plan([first, second])
        self.assertEqual(result["decision"]["method"], "two")
        self.assertTrue(all(r["screening_pass"] for r in result["observations"]))
        return result

    def test_latest_volatile_pass_cannot_replace_control_or_reuse_previous_profile(self):
        result = self.pair(0.75, noise.CONTROL, noise.TREATMENT)
        a, b = result["observations"]
        self.assertGreater(b["gain"], a["gain"])
        self.assertEqual(a["calibration"]["route"], "review_candidate")
        self.assertLess(b["calibration"]["net_lower"], 0)
        self.assertEqual(b["calibration"]["route"], "review")
        self.assertEqual(result["best_screened"], b["candidate"])
        self.unchanged(result)
        self.assertEqual(result["best_review_candidate"], a["candidate"])

    def test_highest_net_lower_bound_wins_even_with_two_eligible_candidates(self):
        result = self.pair(2 / 3, (160,) * 3, (115, 100, 85))
        a, b = result["observations"]
        for row in (a, b):
            self.assertEqual(row["calibration"]["route"], "review_candidate")
        self.assertGreater(b["gain"], a["gain"])
        self.assertGreater(a["calibration"]["net_lower"], b["calibration"]["net_lower"])
        self.assertEqual(result["best_screened"], b["candidate"])
        self.assertEqual(result["best_review_candidate"], a["candidate"])

    def test_stable_gain_can_still_rebase_and_keep_spent_card_time(self):
        f = self.f
        result = f.plan([noise.example(f, (False, False))])
        row = result["observations"][0]
        self.assertEqual(row["calibration"]["route"], "review_candidate")
        future = self.preview(result)
        follow = joint.load(f.root / "next-case.json")
        self.assertEqual(digest(follow["baseline"]), row["candidate"])
        self.assertIn(digest(self.control), future["decision"]["held"])
        self.assertEqual(future["observations"], [])
        self.assertEqual(
            follow["price"]["remaining_card_ns"],
            result["decision"]["screen_budget"]["remaining_ns"],
        )
        self.assertEqual(result["best_review_candidate"], row["candidate"])

    def test_exact_cost_does_not_promote_even_with_a_positive_prior(self):
        # A frozen synthetic prior makes the posterior lower bound positive.
        # The recorded throughput ratio is exactly 160/100, despite float drift.
        f = self.f
        f.policy["cost"] = 0.6

        def fixed(targets, **kwargs):
            return [
                dict(
                    route="probe",
                    posterior=2,
                    sd=0.01,
                    net_lower=1,
                    evidence=[dict(id="prior", evidence=digest(target))],
                )
                for target in targets
            ]

        with patch.object(rank.switch_memory, "recommend_many", side_effect=fixed):
            result = f.plan([noise.example(f, (False, False))])
        row = result["observations"][0]
        self.assertTrue(row["screening_pass"])
        for cell in row["cells"]:
            self.assertEqual(
                5 * cell["treatment"]["throughput_tps"], 8 * cell["control"]["throughput_tps"]
            )
        self.assertAlmostEqual(row["gain"], f.policy["cost"])
        self.assertGreater(row["calibration"]["net_lower"], 0)
        self.assertEqual(row["calibration"]["route"], "review")
        self.unchanged(result)
        self.assertIsNone(result["best_review_candidate"])

    def test_direct_carry_rejects_unqualified_pass_with_valid_remaining_count(self):
        f = self.f
        result = f.plan([noise.example(f)])
        self.assertTrue(result["observations"][-1]["screening_pass"])
        self.assertEqual(result["observations"][-1]["calibration"]["route"], "review")
        advisory = dict(f.policy, budget=f.policy["budget"] - len(result["observations"]))
        with self.assertRaisesRegex(ValueError, "positive net gain review"):
            rank.switch_rebase.carry(f.case, f.policy, result, advisory)

    def test_efficiency_still_stops_at_performance_pass_and_charges_once(self):
        f = self.f
        f.policy["objective"] = rank.EFFICIENCY
        result = f.plan([noise.example(f)])
        row = result["observations"][0]
        step = result["decision"]
        self.assertEqual(row["calibration"]["route"], "review")
        self.assertEqual(step["action"], "screening_pass")
        self.assertEqual(step["remaining"], f.policy["budget"] - 1)
        self.assertEqual(step["screen_budget"]["spent_ns"], row["screen_usage"]["charged_ns"])
        self.assertEqual(result["best_screened"], row["candidate"])
        self.assertIsNone(result["best_review_candidate"])
