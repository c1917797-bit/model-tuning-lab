"""Offline regression for a two-step acquisition with only one affordable trial."""

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_engine
    import switch_joint_rank as rank
    import switch_profile
    import switch_space
    import switch_traffic
    import switch_trial
    from switch_planner import search
    from switch_trial import digest
finally:
    sys.path.pop(0)


class BudgetCases(unittest.TestCase):
    def setUp(self):
        self.case = json.loads((ROOT / "configs/switch_joint.json").read_bytes())
        self.case["workloads"] = [
            dict(input_tokens=q, output_tokens=d, batch=b, weight=w)
            for q, d, b, w in ((4096, 16, 1, 0.6), (512, 256, 3, 0.4))
        ]
        self.case["price"] = dict(
            prefill_tps=1000, decode_tps=250, setup_s=1, card_seconds=1068.1856
        )
        self.profile = switch_profile.analyze(
            ROOT / "examples/switch_profile/communication", expected_ranks=4
        )
        self.policy = dict(budget=4)
        space = switch_space.enumerate_space(self.case)
        self.items = {}
        for cfg, est in zip(space["candidates"], space["estimates"]):
            if est["devices"] != 4:
                continue
            key = digest(cfg)
            self.items[key] = dict(
                candidate=key,
                settings=cfg,
                estimate=est,
                memory=dict(route="review", evidence=[]),
                transfer=None,
                card_seconds=switch_traffic.cost(self.case, cfg, 3),
                **rank.priority(self.case, cfg, self.profile, est),
            )
        self.rows = []
        # Same worst-workload margins as two pairs with treatment/control
        # service time ratios (1.01,1.08) and (0.8,1.12).
        for scale in (1.08, 1.12):
            key = self.select()["request"]["candidate"]
            self.rows.append(
                dict(
                    candidate=key,
                    margins=[1 - scale, 1 - scale, 1 / scale - 1],
                    hard_failures=[],
                    evidence=digest(key),
                    content_sha256=digest(scale),
                )
            )

    def select(self):
        return rank.select(self.case, self.items, self.profile, self.policy, self.rows)

    def test_only_one_trial_fits_card_seconds(self):
        decision = self.select()
        self.assertAlmostEqual(decision["estimated_card_seconds_left"], 379.0336)
        self.assertAlmostEqual(decision["ranking"][0]["card_seconds"], 344.576)
        self.assertEqual(decision["method"], "one")
        self.assertTrue(all(r["two"] == r["one"] for r in decision["ranking"]))
        self.assertEqual(decision["ranking"][0]["one"], max(r["one"] for r in decision["ranking"]))
        self.case.pop("price")
        self.policy["budget"] = 3
        last = self.select()
        self.assertEqual(decision["request"]["candidate"], last["request"]["candidate"])
        self.policy["budget"] = 4
        two = self.select()
        self.assertEqual(two["method"], "two")
        self.assertGreater(decision["ranking"][0]["one"], two["ranking"][0]["one"])

    def test_mixed_costs_and_singleton(self):
        seen = {r["candidate"] for r in self.rows}
        keys = [k for k in self.items if k not in seen][:3]
        self.items = {k: v for k, v in self.items.items() if k in keys or k in seen}
        self.case["price"]["card_seconds"] = 11
        for key in seen:
            self.items[key]["card_seconds"] = 1
        for key, cost in zip(keys, (8, 5, 4)):
            self.items[key]["card_seconds"] = cost
        decision = self.select()
        self.assertEqual(decision["method"], "two")
        by_key = {r["candidate"]: r for r in decision["ranking"]}
        expensive = by_key[keys[0]]
        self.assertEqual(expensive["one"], expensive["two"])
        self.assertTrue(all(by_key[key]["two"] > by_key[key]["one"] for key in keys[1:]))
        self.case["price"]["card_seconds"] = 6
        last = self.select()
        self.assertEqual(last["method"], "one")
        self.assertEqual(last["request"]["candidate"], keys[2])
        self.assertEqual(last["ranking"][0]["one"], last["ranking"][0]["two"])
        self.case["price"]["card_seconds"] = 5
        self.assertEqual(self.select()["action"], "budget_review")

    def test_optional_successor_mask_preserves_draws(self):
        data = ([[0], [1]], [[0.1, -0.1], [-0.1, 0.1]], [[0.25], [0.5], [1.5]])
        all_pairs = [[i != j for j in range(3)] for i in range(3)]
        unrestricted = search(*data)
        self.assertEqual(unrestricted, search(*data, successors=all_pairs))
        mask = [[False, False, False], [False, False, True], [False, True, False]]
        partial = {r["index"]: r for r in search(*data, successors=mask)}
        for row in unrestricted:
            new = partial[row["index"]]
            self.assertEqual(row["one"], new["one"])
            self.assertLessEqual(new["two"], row["two"])
        self.assertEqual(partial[0]["one"], partial[0]["two"])
        for bad in ([[False]], [[0, 0, 0]] * 3, [[True] * 3] * 3):
            with self.assertRaises(ValueError):
                search(*data, successors=bad)


class ControllerCases(unittest.TestCase):
    def test_engine_last_attempt(self):
        def arm(width, time):
            control = dict(seconds=1, correct=8, prompt_ids=digest("p"), ids=digest("a"), tokens=16)
            test = dict(control, seconds=time)
            return dict(
                width=width,
                accepted=True,
                warmup=[control, test],
                samples=[{"1": control, str(width): test}, {str(width): test, "1": control}] * 2,
            )

        source = dict(arms=[arm(2, 0.4), arm(4, 0.4), arm(8, 0.7)])
        self.assertEqual(switch_engine.select(source, []), 4)
        self.assertEqual(switch_engine.select(source, [arm(4, 0.7)]), 2)

    def test_projection_last_attempt_preserves_two_trial_scores(self):
        pool = [32, 16, 8, 4, 2, 1]
        times = [1, 0.7, 0.4, 0.8, 0.8, 0.7, 0.6]
        source = dict(
            results={
                str(w): dict(median_ms=d, timing_ms=[d] * 8, correctness=True)
                for w, d in zip([64] + pool, times)
            }
        )
        two = switch_trial.rank(source, pool, {})
        one = switch_trial.rank(source, pool, {}, remaining=1)
        self.assertEqual((two[0]["rows"], one[0]["rows"]), (2, 8))
        self.assertGreater(one[0]["one"], two[0]["one"])
        self.assertEqual({r["rows"]: r for r in one}, {r["rows"]: r for r in two})

    def test_projection_one_eligible_arm(self):
        pool = [32, 16, 8, 4, 2, 1]
        source = dict(
            results={
                str(w): dict(median_ms=1, timing_ms=[1] * 8, correctness=w in (64, 8))
                for w in [64] + pool
            }
        )
        result = switch_trial.rank(source, pool, {})
        self.assertEqual([r["rows"] for r in result], [8])
        self.assertEqual(result[0]["one"], result[0]["two"])
        self.assertEqual(switch_trial.rank(source, pool, {8: [0, 0, 0.1]}), [])


if __name__ == "__main__":
    unittest.main()
