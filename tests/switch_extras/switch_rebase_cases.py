"""An admitted new control must not resurrect old trials or their numeric labels."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

import switch_joint_cases as fixtures

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    import switch_rebase as history
    from switch_trial import digest
finally:
    sys.path.pop(0)

joint = fixtures.joint
rank = fixtures.rank


class Rebase(unittest.TestCase):
    def setUp(self):
        src = fixtures.Decisions()
        src.setUp()
        self.addCleanup(src.doCleanups)
        self.x = src
        src.case["space"] = {k: [v] for k, v in src.case["baseline"].items()}
        src.case["space"]["prefill_chunk"] = [128, 256, 512, 1024]
        src.space = fixtures.switch_space.enumerate_space(src.case)
        src.policy["case_sha256"] = digest(src.case)
        self.a = src.plan()["decision"]["request"]
        self.bad = src.simulate(self.a, (2, 2))
        self.b = src.plan([self.bad])["decision"]["request"]
        self.good = src.simulate(self.b)
        self.result = src.plan([self.bad, self.good])
        self.profile = dict(src.profile, evidence_sha256=digest("new control profile"))
        self.assertEqual(self.a["treatment"]["prefill_chunk"], 128)
        self.assertEqual(self.b["treatment"]["prefill_chunk"], 256)

    def advance(self):
        x = self.x
        future = joint.preview(x.case, x.policy, self.result, self.profile, x.root, root=x.root)
        return (
            future,
            joint.load(x.root / "next-case.json"),
            joint.load(x.root / "next-policy.json"),
        )

    def test_skip_failed_chunk_instead_of_spending_another_trial(self):
        view, case, policy = self.advance()
        step = view["decision"]
        self.assertEqual(step["remaining"], 2)
        self.assertEqual(step["request"]["treatment"]["prefill_chunk"], 512)
        self.assertIn("failed earlier screen", step["held"][self.a["candidate"]])
        self.assertIn("earlier control", step["held"][digest(self.x.case["baseline"])])
        self.assertEqual(view["observations"], [])
        self.assertEqual(step["request"]["previous"], [])
        self.assertNotIn("gain", str(policy["screened_history"]))
        space = fixtures.switch_space.enumerate_space(case)
        replay = rank.plan(case, space, self.profile, policy, root=self.x.root)
        self.assertEqual(replay["decision"], step)
        stale = dict(self.bad, request_sha256=digest(step["request"]))
        with self.assertRaisesRegex(ValueError, "unscheduled"):
            rank.plan(case, space, self.profile, policy, [stale], root=self.x.root)

    def test_one_relabelled_rank_proof_or_sample_cannot_cross_the_control_change(self):
        view, case, policy = self.advance()
        space = fixtures.switch_space.enumerate_space(case)
        req = view["decision"]["request"]
        for key in ("sample_id", "rank_proofs"):
            obs = self.x.simulate(req)
            obs["cells"][0]["pairs"][0][0][key] = self.bad["cells"][0]["pairs"][0][0][key]
            with self.assertRaisesRegex(ValueError, "stale activation|reused rank proof"):
                rank.plan(case, space, self.profile, policy, [obs], root=self.x.root)

    def test_second_rebase_stops_at_exhaustion(self):
        view, case, policy = self.advance()
        x = self.x
        x.case, x.policy, x.profile = case, policy, self.profile
        x.space = fixtures.switch_space.enumerate_space(case)
        req = view["decision"]["request"]
        passed = x.plan([x.simulate(req)])
        self.assertTrue(passed["observations"][0]["screening_pass"])
        self.assertEqual(passed["decision"]["action"], "no_candidate")
        self.assertFalse(passed["decision"]["held"].get(req["candidate"]))

    def test_multiple_changes_inherit_all_tried_layouts(self):
        x = self.x
        x.case["space"]["prefill_chunk"].append(2048)
        x.space = fixtures.switch_space.enumerate_space(x.case)
        x.policy["case_sha256"] = digest(x.case)
        req = x.plan()["decision"]["request"]
        first = x.plan([x.simulate(req)])
        next1 = joint.preview(x.case, x.policy, first, self.profile, x.root, root=x.root)
        x.case = joint.load(x.root / "next-case.json")
        x.policy = joint.load(x.root / "next-policy.json")
        x.space = fixtures.switch_space.enumerate_space(x.case)
        x.profile = self.profile
        req2 = next1["decision"]["request"]
        second = x.plan([x.simulate(req2)])
        dest = x.root / "second"
        dest.mkdir()
        next2 = joint.preview(
            x.case,
            x.policy,
            second,
            dict(x.profile, evidence_sha256=digest("third")),
            dest,
            root=x.root,
        )
        self.assertEqual(next2["decision"]["remaining"], 2)
        self.assertEqual(len(next2["decision"]["held"]), 2)
        self.assertEqual(
            len(joint.load(dest / "next-policy.json")["screened_history"]["rounds"]), 2
        )

    def test_cannot_rebind_offline_advisory_or_erase_failed_record(self):
        _, case, policy = self.advance()
        broken = deepcopy(policy)
        broken["screened_history"]["rounds"][0]["trials"].pop(0)
        for change in (
            broken,
            dict(policy, budget=3),
            dict(policy, scope="service"),
            dict(policy, profile_sha256=digest("different")),
        ):
            with self.assertRaisesRegex(ValueError, "offline advisory"):
                history.held(case, change)
        with self.assertRaisesRegex(ValueError, "offline advisory"):
            history.held(dict(case, model=dict(case["model"], dtype="FP32")), policy)

    def test_loading_only_next_case_does_not_restore_four_trials_or_failed_layouts(self):
        _, case, policy = self.advance()
        self.assertEqual(policy["budget"], 2)
        default = joint.defaults(case, self.profile)
        self.assertEqual(default["budget"], 4)
        with self.assertRaisesRegex(ValueError, "matching next-policy"):
            rank.plan(
                case,
                fixtures.switch_space.enumerate_space(case),
                self.profile,
                default,
                root=self.x.root,
            )
        reset = deepcopy(policy)
        reset["budget"] = 4
        saved = reset["screened_history"]
        saved["seal"] = history._seal(reset, saved["rounds"])
        with self.assertRaisesRegex(ValueError, "offline advisory"):
            history.held(case, reset)

    def test_only_screened_released_layout_can_become_control(self):
        x = self.x
        self.assertIsNone(
            joint.preview(x.case, x.policy, x.plan([self.bad]), self.profile, x.root, root=x.root)
        )
        bad = deepcopy(self.result)
        bad["requests"][0]["candidate"] = digest("unrelated layout")
        with self.assertRaisesRegex(ValueError, "inconsistent rebase"):
            joint.preview(x.case, x.policy, bad, self.profile, x.root, root=x.root)
        self.assertFalse((x.root / "next-policy.json").exists())
