"""Reorder intact synthetic captures without changing a single rank or request clock."""

from copy import deepcopy
import unittest

import switch_arrival_pipeline_cases as pipeline


class ArrivalOrder(unittest.TestCase):
    def fixture(self, *, timed_only=False, different_tails=False):
        run = pipeline.ArrivalPipeline()
        self.addCleanup(run.doCleanups)
        run.setUp()
        if timed_only:
            del run.f.case["arrival_steps"]
            run.f.policy["case_sha256"] = pipeline.digest(run.f.case)
            run.f.space = pipeline.switch_space.enumerate_space(run.f.case)
            run.request = run.f.plan()["decision"]["request"]

        capture = run.capture

        def replay(*args):
            requests = capture(*args)
            if timed_only:
                del run.proofs[-1]["arrival_steps"]
            elif different_tails and len(run.proofs) > 2:
                # The long requests swap tail rank. Neither one's dispatch changed.
                cfg = run.proofs[-1]["activation"]
                control = all(cfg[k] == v for k, v in run.request["control"].items())
                requests[0][1].update(dispatch_ms=24.245, first_ms=1.99 if control else 2.1)
            elif len(run.proofs) == 6:
                # The candidate in scored pair 2 is late, before the original seal.
                requests[0][1]["first_ms"] = 2.95
            return requests

        run.capture = replay
        return run

    def test_scored_regression_cannot_be_moved_to_warmup(self):
        run = self.fixture()
        receipt = run.collect()
        result = run.f.plan([receipt])
        row = result["observations"][0]
        self.assertEqual(row["hard_failures"], [])
        self.assertFalse(row["screening_pass"])
        self.assertAlmostEqual(row["margins"][0], -0.475)
        self.assertTrue(row["arrival_tail"]["traced"])
        pairs = receipt["cells"][0]["pairs"]
        # Both pairs already have the required control-first order.
        pairs[0], pairs[2] = pairs[2], pairs[0]
        with self.assertRaises(ValueError):
            run.f.plan([receipt])

    def test_followup_compares_the_same_request_when_tail_rank_changes(self):
        run = self.fixture(different_tails=True)
        result = run.f.plan([run.collect()])
        row = result["observations"][0]
        self.assertFalse(row["screening_pass"])
        worst = row["arrival_tail"]["worst"]
        self.assertEqual(worst["control"]["ttft_ms"], 2)
        self.assertEqual(worst["treatment"]["ttft_ms"], 2.1)
        followup = result["decision"]["arrival_followup"]
        self.assertAlmostEqual(followup["queue_delta_ms"], 0)
        self.assertAlmostEqual(followup["post_dispatch_delta_ms"], 0.11)
        self.assertNotEqual(followup["focus"], "check_client_dispatch")
        self.assertFalse(followup["causal"])

    def test_one_arm_cannot_exchange_intact_samples_between_scored_pairs(self):
        run = self.fixture()
        receipt = run.collect()
        for arm in (0, 1):
            changed = deepcopy(receipt)
            pairs = changed["cells"][0]["pairs"]
            pairs[1][arm], pairs[3][arm] = pairs[3][arm], pairs[1][arm]
            with self.subTest(arm=arm), self.assertRaises(ValueError):
                run.f.plan([changed])

    def test_timing_only_receipt_and_batch_reject_unverified_path(self):
        run = self.fixture(timed_only=True)
        receipt = run.collect()
        row = run.f.plan([receipt])["observations"][0]
        self.assertTrue(row["screening_pass"])
        self.assertFalse(row["arrival_tail"]["traced"])
        for level in ("receipt", "batch"):
            changed = deepcopy(receipt)
            target = changed if level == "receipt" else changed["cells"][0]["pairs"][1][0]
            target["arrival_path"] = {"unverified": True}
            with self.subTest(level=level), self.assertRaises(ValueError):
                run.f.plan([changed])

    def test_timing_only_collector_rejects_unverified_release_path(self):
        run = self.fixture(timed_only=True)
        run.fault = lambda i, proof: proof.update(arrival_path={"unverified": True})
        with self.assertRaises(ValueError):
            run.collect()
        self.assertTrue(run.proofs[0]["released"])
