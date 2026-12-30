"""Replay the same synthetic rank events against a different prompt or clock."""

from copy import deepcopy
import unittest

import switch_hypic_joint_cases as fixtures
from switch_joint_cases import digest


class ReplayBinding(unittest.TestCase):
    def setUp(self):
        self.replay = fixtures.ReplayJoint()
        self.replay.setUp()
        self.addCleanup(self.replay.doCleanups)
        self.fx = self.replay.fx
        self.req = self.fx.plan()["decision"]["request"]
        self.original = self.replay.observation(self.req)

    def test_equal_length_prompt_change_requires_new_observation(self):
        stale = deepcopy(self.original)
        # Generate a new planner request for a different prompt set, preserving
        # physical workload, request IDs, lengths and candidate configuration.
        prompt = digest("different input, same length")
        self.fx.ref[0][0]["prompt_sha256"] = prompt
        self.fx.policy["references"] = list(map(digest, self.fx.ref))
        request = self.fx.plan()["decision"]["request"]
        self.assertNotEqual(digest(request), digest(self.req))
        self.assertEqual(request["candidate"], self.req["candidate"])
        fresh = self.replay.observation(request)
        self.assertEqual(len(self.fx.plan([fresh])["observations"]), 1)

        # The outer request and stream agree with the new reference, but
        # the original per-rank observations are intentionally untouched.
        stale["request_sha256"] = digest(request)
        cell = stale["cells"][0]
        cell["reference"][0]["prompt_sha256"] = prompt
        for pair in cell["pairs"]:
            for arm in pair:
                arm["requests"][0]["prompt_sha256"] = prompt
        with self.assertRaises(ValueError):
            self.fx.plan([stale])

    def test_retiming_a_losing_candidate_cannot_create_a_win_with_old_events(self):
        row = self.fx.plan([self.original])["observations"][0]
        self.assertLess(row["gain"], 0)
        stale = deepcopy(self.original)
        for cell in stale["cells"]:
            for pair in cell["pairs"][1:]:
                candidate = next(b for b in pair if b["arm"] == self.req["candidate"])
                for response in candidate["requests"]:
                    response.update(first_ms=1, last_ms=2, end_ms=3)
        with self.assertRaises(ValueError):
            self.fx.plan([stale])
