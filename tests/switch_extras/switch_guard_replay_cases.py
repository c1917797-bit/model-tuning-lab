"""Exercise repeated positions, frozen selection, budget charging and the no-peeking rule."""

from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_guard_replay as audit
    from switch_gdn_controls import ARMS, SQUARE
    from switch_trial import digest

policy = audit.policy


def design():
    records = {}
    rows = []
    for i, b in enumerate((1, 5, 8)):
        index = (b, 8)
        point = dict(
            batch=b,
            limit=8,
            name="tail",
            features=[b / 8, 0.5],
            cuts=[8, 7, 1],
            margins=[0.11 - i * 0.05, -0.03 - i * 0.04, 0.05],
            cleared=False,
        )
        records[index, "tail"] = point
        rows.append(dict(point, active_ns=10, successors=[[k, 8] for k in (1, 5, 8) if k != b]))
    return records, dict(
        training_sha256=digest(list(records.values())), budget_active_ns=20, ranking=rows, seed=719
    )


def times(step):
    blocks = []
    for i in range(2):
        for j in range(8):
            row = dict(
                worker=i,
                block=j,
                order=[ARMS[k] for k in SQUARE[(i + j) % 4]],
                times={a: {f"step{k}": 100 for k in range(1, 9)} for a in ARMS},
            )
            row["times"]["patched"][step] = 120
            blocks.append(row)
    return blocks


class GuardReplay(unittest.TestCase):
    def setUp(self):
        self.bank, self.forecast = design()

    def plan(self, minimum=0):
        return policy.freeze(self.bank, self.forecast, minimum)

    def test_second_uses_only_observed_margins_and_old_features(self):
        plan = self.plan()
        k = policy.key(plan["ranking"][0])
        observed = deepcopy(self.bank[k, "tail"])
        branch = policy.advance(self.bank, self.forecast, plan, observed, 10)
        self.assertTrue(branch["second"])
        self.assertNotEqual(list(k), branch["second"])
        observed["features"] = [991, 992, 993]
        self.assertEqual(branch, policy.advance(self.bank, self.forecast, plan, observed, 10))
        observed["margins"][1] = -1
        self.assertNotEqual(
            branch["probabilities"],
            policy.advance(self.bank, self.forecast, plan, observed, 10)["probabilities"],
        )

    def test_realized_cost_can_close_but_never_open_frozen_edges(self):
        plan = self.plan()
        first = self.bank[policy.key(plan["ranking"][0]), "tail"]
        self.assertEqual(
            policy.advance(self.bank, self.forecast, plan, first, 11)["stop"],
            "no_affordable_successor",
        )
        self.forecast["budget_active_ns"] = 19
        for row in self.forecast["ranking"]:
            row["successors"] = []
        plan = self.plan()
        first = self.bank[policy.key(plan["ranking"][0]), "tail"]
        self.assertEqual(
            policy.advance(self.bank, self.forecast, plan, first, 1)["stop"],
            "no_affordable_successor",
        )

    def test_no_second_outcome_after_success_low_probability_or_overspend(self):
        for price, passed, minimum, expected in [
            (10, True, 0, "first_passed"),
            (10, False, 1, "below_floor"),
            (21, False, 0, "budget_spent"),
        ]:
            seen = []

            def reveal(k, name):
                seen.append(k)
                self.assertEqual(len(seen), 1)
                point = self.bank[k, name]
                return (dict(point, margins=[0.2] * 3, cleared=True) if passed else point), price

            result = policy.replay(self.bank, self.forecast, self.plan(minimum), reveal)
            self.assertEqual(result["stop"], expected)
            self.assertEqual(result["overshoot_ns"], max(price - 20, 0))
            self.assertEqual(len(seen), 1)

    def test_pay_for_both_misses_once_and_report_second_overrun(self):
        calls = defaultdict(int)

        def reveal(k, name):
            calls[k] += 1
            return self.bank[k, name], (10 if len(calls) == 1 else 12)

        plan = self.plan()
        result = policy.replay(self.bank, self.forecast, plan, reveal)
        self.assertEqual((len(calls), max(calls.values())), (2, 1))
        self.assertEqual((result["spent_active_ns"], result["overshoot_ns"]), (22, 2))
        self.assertFalse(result["production_evidence"])
        self.assertIsNone(result["realized_savings_ns"])
        before = dict(plan, ranking=plan["ranking"][::-1])
        with self.assertRaises(ValueError):
            policy.replay(self.bank, self.forecast, before, reveal)
        self.assertEqual(max(calls.values()), 1)

    def test_zero_budget_and_invalid_inputs(self):
        for limit in (-1, True, float("nan"), 1.1):
            with self.assertRaises(ValueError):
                self.plan(limit)
        self.forecast.update(ranking=[], budget_active_ns=0)
        plan = self.plan()
        empty = policy.replay(self.bank, self.forecast, plan, lambda *_: self.fail("peeked"))
        self.assertEqual(empty["stop"], "no_affordable_start")
        self.assertIsNone(policy.score(plan, {})["one_brier"])

    def test_unmatched_first_or_altered_bank_cannot_update_policy(self):
        plan = self.plan()
        first = self.bank[policy.key(plan["ranking"][0]), "tail"]
        for fake in (
            dict(first, cuts=[1] * 16),
            dict(first, cleared=True),
            dict(first, margins=[float("nan")] * 3),
        ):
            with self.assertRaises(ValueError):
                policy.advance(self.bank, self.forecast, plan, fake, 10)
        first["features"][0] = 9
        with self.assertRaises(ValueError):
            self.plan()

    def test_matching_patch_control_can_redirect_an_apparent_lead(self):
        samples = times("step2")
        for row in samples:
            row["times"]["placebo"]["step2"] = 140
        arms = ("patched", "placebo")
        observed = dict(
            metrics=audit.previous.noise.assess(samples, arms),
            peak=audit.previous.peaks.peak_profile(samples, arms),
        )
        families = ("shared", "distinct")
        observations = {
            f: dict(prior=observed, repeat=observed, supported=["step2"]) for f in families
        }
        options = dict(patched=dict(families=observations))
        feedback = dict(choices=[dict(batch=1, limit=5, options=options)])
        grids = {(f + "-1", 5): samples for f in families}
        result = audit.panel.inspect(feedback, grids, grids)
        self.assertEqual(result["summary"]["matched_repeat"]["repeated"], 2)
        self.assertEqual(result["summary"]["native_repeat"]["repeated"], 0)
        self.assertEqual(len(result["actions"]), 2)
        for item in result["actions"]:
            self.assertTrue(item["overlapping_control"])
            self.assertEqual(item["action"], "inspect_noise")

    def test_distinct_position_and_cluster_sensitivity(self):
        same = audit.panel.compare(times("step2"), times("step2"), "native", ("patched",))
        self.assertEqual(same["repeated"], ["step2"])
        self.assertGreaterEqual(same["repeat"]["step2"]["square_max_tail"], 1)
        self.assertEqual(same["leads"], [])
        moved = audit.panel.compare(times("step2"), times("step3"), "native", ("patched",))
        self.assertEqual(moved["repeated"], [])
        self.assertEqual(moved["peak"]["anchors"], [f"step{i}" for i in range(1, 9)])


if __name__ == "__main__":
    unittest.main()
