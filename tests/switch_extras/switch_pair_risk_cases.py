"""Paired synthetic screens: one slow repeat can outweigh all median gains."""

from copy import deepcopy
import unittest

import switch_joint_cases as fixtures
from switch_joint_cases import digest, rank, switch_space


class PairRisk(unittest.TestCase):
    def setUp(self):
        f = self.f = fixtures.Decisions()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.case["space"] = {k: [v] for k, v in f.case["baseline"].items()}
        f.case["space"]["max_num_batched_tokens"] = [4096, 8192]
        f.case["price"] = dict(prefill_tps=1000, decode_tps=250, setup_s=1, card_seconds=100000)
        f.space = switch_space.enumerate_space(f.case)
        f.policy["case_sha256"] = digest(f.case)

    def run_pair(self, repeats=3, *, slow=None, both=False):
        f = self.f
        f.policy["repeats"] = repeats
        req = f.plan()["decision"]["request"]
        rec = f.simulate(req)
        for i, cell in enumerate(rec["cells"]):
            pairs = cell["pairs"]
            while len(pairs) <= repeats:
                # Preserve the frozen AB/BA order and give each repetition fresh IDs.
                pair = deepcopy(pairs[-2])
                for arm in pair:
                    sid = digest([i, len(pairs), req["candidate"], arm["arm"]])
                    arm["sample_id"] = sid
                    arm["rank_proofs"] = {str(k): digest([sid, k]) for k in range(4)}
                pairs.append(pair)
            if slow is not None and (i == 1 or both):
                treatment = next(a for a in pairs[slow] if a["arm"] == req["candidate"])
                for row in treatment["requests"]:
                    row.update(first_ms=200, last_ms=400, end_ms=600)
        return f.plan([rec])

    def assert_not_promoted(self, result):
        row = result["observations"][0]
        self.assertEqual(row["hard_failures"], [])
        self.assertFalse(row["screening_pass"])
        self.assertIsNone(result["best_screened"])
        self.assertIsNone(result["best_review_candidate"])
        self.assertNotEqual(row["calibration"]["route"], "review_candidate")

    def test_second_workload_takes_606_ms_instead_of_18_ms(self):
        # Control 6/6/6 ms vs treatment 3/3/600 ms, with identical answers.
        self.assert_not_promoted(self.run_pair(slow=-1))

    def test_seven_repeats_do_not_hide_one_slow_round_for_both_workloads(self):
        self.assert_not_promoted(self.run_pair(7, slow=-1, both=True))

    def test_efficiency_charges_the_failed_trial_and_continues(self):
        self.f.policy["objective"] = rank.EFFICIENCY
        result = self.run_pair(slow=-1)
        row = result["observations"][0]
        decision = result["decision"]
        self.assertEqual(decision["remaining"], self.f.policy["budget"] - 1)
        self.assertEqual(decision["screen_budget"]["spent_ns"], row["screen_usage"]["charged_ns"])
        self.assertGreater(decision["screen_budget"]["spent_ns"], 0)
        self.assertEqual(decision["action"], "screen")
        self.assertNotEqual(decision["request"]["candidate"], row["candidate"])
        self.assert_not_promoted(result)

    def test_stable_repeats_and_slow_warmup_are_eligible(self):
        for slow in (None, 0):
            with self.subTest(warmup=slow):
                result = self.run_pair(slow=slow, both=True)
                row = result["observations"][0]
                self.assertTrue(row["screening_pass"])
                self.assertEqual(result["best_screened"], row["candidate"])
                self.assertEqual(result["best_review_candidate"], row["candidate"])
                self.assertEqual(row["calibration"]["route"], "review_candidate")
