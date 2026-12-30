"""Planner invariants using the local CPU profile parser and synthetic width features."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    import switch_joint as joint
    import switch_joint_rank as rank
    import switch_profile
    import switch_rewrite_diagnosis as diagnosis
    import switch_space as space
    from switch_trial import digest


class ChunkEffect(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = switch_profile.analyze(joint.EXAMPLES / "compute", expected_ranks=4)
        # Exercise the fixed-width ranking path only. These are synthetic inputs,
        # not a profiler bundle, a service measurement or a performance claim.
        host = dict(launch=0, compile=0, queue=0, sync=0, capacity=0, schedule=0.1)
        widths = [
            dict(
                batch=b,
                chain=host,
                coverage_error=0,
                communication=0,
                communication_tail=0,
                memory=0,
                prefill_compute=0.75,
                mixed=0,
                decode_compute=0.25,
            )
            for b in (1, 5, 8, 16)
        ]
        cls.rewrite = dict(
            cls.profile,
            source="rewrite_msprof",
            chain_context=host,
            width_context=widths,
            evidence_sha256=digest(["synthetic", widths]),
            execution_fingerprints=[digest("synthetic execution")],
        )

    def setUp(self):
        self.case = joint.load(joint.CONFIG)
        self.case["chunked_prefill"] = False
        self.base = self.case["baseline"]
        self.base["max_num_batched_tokens"] = 8192
        self.case["space"] = {k: [v] for k, v in self.base.items()}
        self.case["space"]["max_num_batched_tokens"] = [8192, 9000]

    def choose(self, chunks, profile):
        self.case["space"]["prefill_chunk"] = chunks
        if profile is self.rewrite:
            self.case["rewrite_profile_sha256"] = profile["evidence_sha256"]
        policy = joint.defaults(self.case, profile)
        result = rank.plan(self.case, space.enumerate_space(self.case), profile, policy)
        return result["decision"]

    def test_domain_order_does_not_change_the_representative(self):
        for domain, expected in (([2048, 1], 1), ([1, 2048], 1), ([1, 1024, 2048], 1024)):
            with self.subTest(domain=domain):
                self.case["space"]["prefill_chunk"] = domain
                design = space.enumerate_space(self.case)
                self.assertEqual(design["evaluated"], 1)
                self.assertEqual(
                    design["candidates"],
                    [dict(self.base, max_num_batched_tokens=9000, prefill_chunk=expected)],
                )

    def test_no_inactive_compute_memory_or_gp_signal(self):
        left, right = [
            dict(self.base, max_num_batched_tokens=9000, prefill_chunk=n) for n in (1, 2048)
        ]
        for profile in (self.profile, self.rewrite):
            with self.subTest(profile=profile.get("source"), check="priority"):
                a, b = [
                    rank.priority(self.case, cfg, profile, space.estimate(self.case, cfg))
                    for cfg in (left, right)
                ]
                self.assertEqual(a["hints"], b["hints"])
                self.assertEqual(a["primary_mechanisms"], 1)
                self.assertEqual(a["hints"]["compute_path"], 0)
            with self.subTest(profile=profile.get("source"), check="GP"):
                self.assertEqual(
                    rank.encode(self.case, left, profile), rank.encode(self.case, right, profile)
                )

    def test_only_the_budget_changes(self):
        decision = self.choose([2048, 1], self.profile)
        self.assertEqual(decision["action"], "screen")
        self.assertEqual(decision["request"]["attribution"], "single-mechanism")
        self.assertEqual(decision["request"]["primary_mechanisms"], 1)

    def test_no_compute_hypothesis_from_a_disabled_chunk(self):
        for domain in ([2048, 1], [1, 2048]):
            with self.subTest(domain=domain):
                decision = self.choose(domain, self.rewrite)
                self.assertEqual(decision["action"], "profile_review")
                self.assertEqual(decision["reason"], "no_directional_candidate")
                self.assertIn("max_num_batched_tokens", decision["review_axes"])
                self.assertLessEqual(set(decision["review_axes"]), set(diagnosis.AXES["compute"]))
                self.assertNotIn("request", decision)

    def test_enabled_chunks_still_inform_the_compute_search(self):
        self.case["chunked_prefill"] = True
        self.case["space"]["max_num_batched_tokens"] = [8192]
        decision = self.choose([1024, 2048], self.rewrite)
        self.assertEqual(decision["action"], "screen")
        chosen = decision["request"]["treatment"]
        self.assertEqual(chosen, dict(self.base, prefill_chunk=2048))
        for profile in (self.profile, self.rewrite):
            self.assertNotEqual(
                rank.encode(self.case, self.base, profile), rank.encode(self.case, chosen, profile)
            )
