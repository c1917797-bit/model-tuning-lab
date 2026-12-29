"""An MTP comparison must not subtract estimates for unrelated workload classes."""

from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import sys
import unittest

import switch_speculation_cases as fixture

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_joint as joint
    import switch_joint_rank as rank
    import switch_space as space
    import switch_speculation as spec
    from switch_trial import digest
finally:
    sys.path.pop(0)


class WithinWorkload(unittest.TestCase):
    def setUp(self):
        c = self.case = joint.load(joint.CONFIG)
        c.pop("evidence")
        c["synthetic"] = True
        c["workloads"] = c["workloads"][:2]
        self.base = c["baseline"]
        self.base["mtp"] = 1
        self.cfg = dict(self.base, mtp=2)
        c["space"] = {k: [v] for k, v in self.base.items()}
        c["space"]["mtp"] = [1, 2, 3]
        fixture.enable(c)
        self.profile = dict(
            dominant="compute",
            evidence_sha256=digest("fixture"),
            features=dict(compute=1, communication=0, memory=0, gap=0),
        )
        fixture.add(c, self.base, index=0, accepted=0, draft=80, verify=120)
        fixture.add(c, self.base, index=1, draft=10, verify=90)
        for i in range(2):
            fixture.add(c, self.cfg, index=i, draft=80, verify=120)

    def plan(self):
        c, p = self.case, self.profile
        return rank.plan(c, space.enumerate_space(c), p, joint.defaults(c, p))["decision"]

    def compare(self, cfg):
        return spec.compare(
            self.case, cfg, spec.signals(self.case, cfg), spec.signals(self.case, self.base)
        )

    def test_two_steps_hurt_one_class_despite_improving_the_old_minimum(self):
        c = self.case
        self.assertEqual(spec.signals(c, self.base)["net_gain"], -0.5)
        self.assertEqual(spec.signals(c, self.cfg)["net_gain"], 0.5)
        outcome = self.plan()
        by_step = {r["settings"]["mtp"]: r for r in outcome["ranking"]}
        comparison = by_step[2]["draft_comparison"]
        self.assertEqual(comparison["score"], -0.2)
        self.assertEqual(comparison["limiting_workload"], digest(c["workloads"][1]))
        self.assertEqual([x["contrast"] for x in comparison["cells"]], [2 / 3, -0.2])
        self.assertLess(by_step[2]["hints"]["compute_path"], 0)
        # Third step has no observation. It must not get positive credit either.
        self.assertLessEqual(by_step[3]["hints"]["compute_path"], 0)
        # Add a third, genuinely better candidate (but with a smaller global minimum).
        third = dict(self.base, mtp=3)
        fixture.add(c, third, index=0, draft=175, verify=200)
        fixture.add(c, third, index=1, draft=50, verify=100)
        self.assertLess(spec.signals(c, third)["net_gain"], spec.signals(c, self.cfg)["net_gain"])
        better = self.plan()
        self.assertEqual(better["request"]["treatment"], third)
        self.assertGreater(better["ranking"][0]["draft_comparison"]["score"], 0)
        self.assertFalse(better["device_requested"])

    def test_no_pairing_by_repeat_index_or_cancellation_by_missing_data(self):
        c = self.case
        first = c["speculation"]["history"][1]
        first["payload"]["runs"][1]["verify_round_ns"] = 990
        fixture._seal(first)
        spec.validate(c)
        self.assertEqual(self.compare(self.cfg)["score"], -0.2)
        self.assertEqual(self.compare(self.base)["score"], 0)
        first["payload"]["runs"].reverse()
        fixture._seal(first)
        self.assertEqual(self.compare(self.cfg)["score"], -0.2)
        c["speculation"]["history"].pop()
        self.assertFalse(self.compare(self.cfg)["complete"])
        self.assertLessEqual(self.compare(self.cfg)["score"], 0)
        self.assertLessEqual(self.compare(dict(self.base, mtp=0))["score"], 0)

    def test_shared_gain_does_not_hide_location_of_failure_from_gp(self):
        c = self.case
        prior = rank.encode(c, self.cfg, self.profile)
        packets = c["speculation"]["history"]
        for a, b in zip(packets[0]["payload"]["runs"], packets[1]["payload"]["runs"]):
            for key in ("draft_round_ns", "verify_round_ns"):
                a[key], b[key] = b[key], a[key]
        for packet in packets[:2]:
            fixture._seal(packet)
        spec.validate(c)
        self.assertNotEqual(prior, rank.encode(c, self.cfg, self.profile))

    def test_integer_cost_precision_survives_extreme_ns_and_small_changes(self):
        run = deepcopy(self.case["speculation"]["history"][2]["payload"]["runs"][0])
        n = 2**59
        run.update(native_step_ns=n, draft_round_ns=n)
        # 3 tokens per round. One nanosecond must not disappear before comparison.
        for change in (-1, 0, 1):
            run["verify_round_ns"] = 2 * n + change
            result = spec._run(run, 2, 1, 15, True)
            self.assertEqual(result["net_gain"], float(Fraction(-change, 3 * n + change)))
            self.assertEqual(Fraction(*result["speed_ratio"]), Fraction(3 * n, 3 * n + change))
