"""Offline regressions for budgeted one- and two-step acquisition."""

from itertools import product
import json
import math
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_engine
    import switch_joint_rank as rank
    import switch_planner
    import switch_profile
    import switch_space
    import switch_traffic
    import switch_trial
    from switch_planner import search
    from switch_trial import digest
finally:
    sys.path.pop(0)

EFFICIENCY = "pass_probability_per_card_second"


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
        self.seed_history(same_device_count=True)

    def seed_history(self, *, same_device_count):
        self.policy["same_device_count"] = same_device_count
        space = switch_space.enumerate_space(self.case)
        self.items = {}
        for cfg, est in zip(space["candidates"], space["estimates"]):
            if same_device_count and est["devices"] != 4:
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

    def test_shortlist_must_not_hide_the_only_affordable_pair(self):
        self.case["price"]["card_seconds"] = 1123.008
        self.seed_history(same_device_count=False)
        decision = self.select()
        self.assertAlmostEqual(decision["estimated_card_seconds_left"], 520)
        seen = {r["candidate"] for r in self.rows}
        options = [v for k, v in self.items.items() if k not in seen]
        self.assertGreater(len(options), 12)
        cheap = [v for v in options if v["estimate"]["devices"] == 2]
        self.assertEqual(len(cheap), 2)
        self.assertAlmostEqual(sum(v["card_seconds"] for v in cheap), 516.864)
        self.assertEqual(decision["method"], "two")
        ranked = {r["candidate"]: r for r in decision["ranking"]}
        self.assertEqual(len(ranked), 12)
        for item in cheap:
            row = ranked[item["candidate"]]
            self.assertGreater(row["two"], row["one"])
        chosen = decision["request"]["candidate"]
        self.assertIn(chosen, {v["candidate"] for v in cheap})
        self.rows.append(
            dict(
                candidate=chosen,
                margins=[0, 0, 0],
                hard_failures=[],
                evidence=digest(chosen),
                content_sha256=digest(1),
            )
        )
        final = self.select()
        self.assertEqual(final["method"], "one")
        self.assertAlmostEqual(final["estimated_card_seconds_left"], 261.568)
        self.assertEqual({chosen, final["request"]["candidate"]}, {v["candidate"] for v in cheap})
        # A promising one-shot experiment can still win on its own probability.
        expensive = [v for v in ranked.values() if v["estimate"]["devices"] == 4]
        self.assertTrue(expensive)
        self.assertTrue(all(v["two"] == v["one"] for v in expensive))
        self.rows.pop()
        for row in self.rows:
            row["margins"] = [0.25, 0.25, 1 / 0.75 - 1]
        self.assertEqual(self.select()["ranking"][0]["estimate"]["devices"], 4)

    def test_equal_card_cost_does_not_change_the_shortlist_or_scores(self):
        self.case["price"]["card_seconds"] = 2000
        priced = self.select()
        self.case.pop("price")
        unpriced = self.select()
        self.assertEqual(priced["method"], "two")
        self.assertEqual(priced["ranking"], unpriced["ranking"])
        self.assertEqual(priced["request"]["candidate"], unpriced["request"]["candidate"])

    def test_explicit_efficiency_changes_one_step_only_when_requested(self):
        self.seed_history(same_device_count=False)
        self.policy["budget"] = 3
        # A strict rate/probability tradeoff across the full priced pool.
        for row, scale in zip(self.rows, (1.11, 1.14)):
            row.update(margins=[1 - scale, 1 - scale, 1 / scale - 1], screening_pass=False)
        default = self.select()["ranking"]
        self.policy["objective"] = "pass_probability"
        self.assertEqual(default, self.select()["ranking"])
        self.policy["objective"] = EFFICIENCY
        decision = self.select()
        self.assertEqual(decision["method"], "one")
        selected = decision["ranking"][0]
        self.assertGreater(default[0]["one"], selected["one"])
        self.assertGreater(selected[EFFICIENCY], default[0]["one"] / default[0]["card_seconds"])
        self.assertEqual(selected[EFFICIENCY], max(r[EFFICIENCY] for r in decision["ranking"]))
        self.assertAlmostEqual(selected["pass_probability"], selected["one"])
        self.assertAlmostEqual(selected["expected_card_seconds"], selected["card_seconds"])
        self.assertEqual(selected["continuation_probability"], 0)

    def test_efficiency_charges_only_useful_failure_continuations(self):
        # One success. Only the first failure justifies its extra unit of cost.
        score = switch_planner._efficiency(
            [True, False, False, False],
            1,
            [(4, [1, 1, 0.2, 0.3]), (1, [1, 0.5, 0.2, 0])],
        )
        self.assertAlmostEqual(score["pass_probability"], 0.375)
        self.assertAlmostEqual(score["expected_card_seconds"], 1.25)
        self.assertAlmostEqual(score[EFFICIENCY], 0.3)
        self.assertAlmostEqual(score["continuation_probability"], 0.25)
        tie = switch_planner._efficiency([True, False], 1, [(1, [1, 0.5])])
        self.assertEqual(tie["continuation_probability"], 0)
        self.assertEqual(tie["expected_card_seconds"], 1)

    def test_efficiency_matches_exhaustive_conditional_policies(self):
        rng = random.Random(44)
        for _ in range(50):
            success = [rng.random() < 0.35 for _ in range(4)]
            first = rng.randint(1, 10)
            choices = [
                (rng.randint(1, 8), [rng.randint(0, 8) / 8 for _ in success]) for _ in range(3)
            ]
            # Enumerate stop/continue independently on each failed first draw.
            policies = [
                [(0, 1)] if ok else [(0, 0)] + [(c, p[i]) for c, p in choices]
                for i, ok in enumerate(success)
            ]
            optimum = max(
                sum(p for _, p in policy) / (len(success) * first + sum(c for c, _ in policy))
                for policy in product(*policies)
            )
            result = switch_planner._efficiency(success, first, choices)
            self.assertAlmostEqual(result[EFFICIENCY], optimum, places=12)

    def test_efficiency_replans_only_from_verified_prefix(self):
        sys.path.insert(0, str(Path(__file__).parent))
        try:
            import switch_joint_cases as fixtures
        finally:
            sys.path.pop(0)
        fixture = fixtures.Decisions()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.case["price"] = dict(self.case["price"], card_seconds=2000)
        fixture.policy.update(objective=EFFICIENCY, case_sha256=digest(fixture.case))
        history = []
        # Leave both positive and negative continuation values after the
        # ranking also checks the best one-step policy outside the shortlist.
        for scale in (1.04, 1.29):
            step = fixture.plan(history)["decision"]
            history.append(fixture.simulate(step["request"], (scale, scale)))
        first = fixture.plan(history)["decision"]
        self.assertEqual(first["method"], "two")
        for scale, action in (
            (1.001, "screen"),
            (1.10, "efficiency_stop"),
            (0.9, "screening_pass"),
        ):
            receipt = fixture.simulate(first["request"], (scale, scale))
            receipt["continuation_floor"] = 0  # an untrusted annotation cannot force another trial
            result = fixture.plan(history + [receipt])["decision"]
            self.assertEqual(result["action"], action)
            self.assertEqual(result["remaining"], 1)
            self.assertEqual("request" in result, action == "screen")
            if action != "screening_pass":
                self.assertEqual(result["continuation_floor"], first["ranking"][0][EFFICIENCY])
                self.assertEqual(result["ranking"][0]["continuation_value"] > 0, action == "screen")
        seed = fixture.plan()["decision"]
        passed = fixture.simulate(seed["request"])
        early = fixture.plan([passed])["decision"]
        self.assertEqual((early["action"], early["remaining"]), ("screening_pass", 3))
        with self.assertRaisesRegex(ValueError, "no further trial"):
            fixture.plan([passed, passed])
        # A relative improvement can still miss a frozen absolute TTFT goal.
        fixture.case["baseline_goals"] = [
            dict(workload_sha256=digest(w), max_ttft_ms=0.5, max_tpot_ms=2, min_throughput_tps=1)
            for w in fixture.case["workloads"]
        ]
        fixture.policy["case_sha256"] = digest(fixture.case)
        seed = fixture.plan()["decision"]
        missed = fixture.plan([fixture.simulate(seed["request"])])
        self.assertFalse(missed["observations"][0]["screening_pass"])
        self.assertEqual(missed["decision"]["action"], "screen")

    def test_efficiency_budget_stop_and_hard_mask(self):
        self.case["price"]["card_seconds"] = 1123.008
        self.seed_history(same_device_count=False)
        self.policy["objective"] = EFFICIENCY
        result = self.select()
        self.assertEqual(result["method"], "two")
        self.assertTrue(any(v["continuation_probability"] > 0 for v in result["ranking"]))
        for row in result["ranking"]:
            self.assertLessEqual(row["expected_total_card_seconds"], 1123.008)
            self.assertLessEqual(row["continuation_probability"], 1 - row["one"])
            if row["estimate"]["devices"] == 4:
                self.assertEqual(row["continuation_probability"], 0)
            self.assertAlmostEqual(
                row["expected_card_seconds"],
                row["card_seconds"] + 258.432 * row["continuation_probability"],
            )
            self.assertAlmostEqual(
                row[EFFICIENCY], row["pass_probability"] / row["expected_card_seconds"]
            )
            self.assertGreaterEqual(row[EFFICIENCY], row["one"] / row["card_seconds"])
        self.rows = self.rows[:1]
        self.rows[0].update(screening_pass=True, margins=[0.1] * 3)
        self.case["price"]["card_seconds"] = self.items[self.rows[0]["candidate"]]["card_seconds"]
        stop = self.select()
        self.assertEqual(stop["action"], "screening_pass")
        self.assertEqual(stop["remaining"], 3)
        self.assertEqual(stop["estimated_card_seconds_left"], 0)
        self.assertNotIn("request", stop)

    def test_efficiency_rejects_missing_price_and_unknown_objective(self):
        self.policy["objective"] = "unsupported"
        with self.assertRaises(ValueError):
            self.select()
        self.policy["objective"] = EFFICIENCY
        self.case.pop("price")
        with self.assertRaisesRegex(ValueError, "price"):
            self.select()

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
        # A second slot can change the optimum, but must never redraw a
        # first-step forecast. A shared best candidate in both slots is valid.
        self.assertEqual(
            {r["candidate"]: r["one"] for r in decision["ranking"]},
            {r["candidate"]: r["one"] for r in two["ranking"]},
        )
        self.assertEqual(two["ranking"][0]["two"], max(r["two"] for r in two["ranking"]))
        self.assertGreater(two["ranking"][0]["two"], decision["ranking"][0]["one"])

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

        for times in ((0.4, 0.4, 0.7), (1.2, 0.7, 1.4), (0.4, 0.4, 0.4, 0.7)):
            source = dict(arms=[arm(w, t) for w, t in zip((2, 4, 8, 16), times)])
            first = switch_engine.select(source, [])
            seen = [arm(first, 0.7)]
            trained = source["arms"] + seen
            left = [a["width"] for a in source["arms"] if a["width"] != first]
            forecasts = search(
                [[math.log2(a["width"]), int(i >= len(times))] for i, a in enumerate(trained)],
                [switch_engine.points(a) for a in trained],
                [[math.log2(w), 1] for w in left],
            )
            chosen = switch_engine.select(source, seen)
            by_width = {left[s["index"]]: s["one"] for s in forecasts}
            self.assertEqual(by_width[chosen], max(by_width.values()))
            if len(left) == 2:
                # With a single follow-up the two orders describe the same union.
                self.assertEqual(forecasts[0]["two"], forecasts[1]["two"])
        # With three widths left the adaptive optimum can legitimately differ
        # from the single trial the engine is still authorized to run.
        self.assertGreater(by_width[chosen], forecasts[0]["one"])
        self.assertGreater(forecasts[0]["two"], max(forecasts, key=lambda s: s["one"])["two"])

    def test_projection_last_attempt_preserves_two_trial_scores(self):
        pool = [32, 16, 8, 4, 2, 1]
        for times in ([1, 0.7, 0.4, 0.8, 0.8, 0.7, 0.6], [1, 1.2, 0.9, 1, 0.6, 0.7, 1.2]):
            source = dict(
                results={
                    str(w): dict(median_ms=d, timing_ms=[d] * 8, correctness=True)
                    for w, d in zip([64] + pool, times)
                }
            )
            two = switch_trial.rank(source, pool, {})
            one = switch_trial.rank(source, pool, {}, remaining=1)
            for results, metric in ((two, "two"), (one, "one")):
                order = [(round(r[metric], 2), r["expected_gain"]) for r in results]
                self.assertEqual(order, sorted(order, reverse=True))
            self.assertEqual({r["rows"]: r for r in one}, {r["rows"]: r for r in two})
        self.assertGreater(one[0]["one"], two[0]["one"])
        self.assertGreater(two[0]["two"], one[0]["two"])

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
