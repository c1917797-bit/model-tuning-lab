"""Compare joint selection with the legacy GP on every legal directed edge."""

import unittest

import switch_budget_cases as data

rank = data.rank
RATE = rank.EFFICIENCY
NS = 10**9

# Short identifiers only select layouts from the local synthetic fixture.
# Two paid trials followed by the same twelve initially retained options.
PREFIX = {"ba4b8296", "c954345b"}
POOL = set(
    "e37d5d9f 46a5c3d5 987eeafb 0235b8d7 d7fe6e18 9d50ab0d "
    "4c0896a4 a8846149 84795d28 aadbe813 85156b4d 3ed0d4f3".split()
)


class FullLookahead(unittest.TestCase):
    def setUp(self):
        self.f = f = data.BudgetCases()
        f.setUp()
        f.case["price"]["card_seconds"] = 2000
        f.policy.update(objective=RATE)
        self.seen = {r["candidate"] for r in f.rows}
        self.assertEqual({key[:8] for key in self.seen}, PREFIX)
        self.assertEqual(len(f.items), len({key[:8] for key in f.items}))

    def small_pool(self, outside, scales):
        f = self.f
        ids = PREFIX | POOL | {outside}
        f.items = {k: v for k, v in f.items.items() if k[:8] in ids}
        self.assertEqual(len(f.items), 15)
        for row, scale in zip(f.rows, scales):
            row["margins"] = [1 - scale, 1 - scale, 1 / scale - 1]
        return next(key for key in f.items if key.startswith(outside))

    def scores(self, keys, mask):
        """One direct solver call, independent of all shortlist and promotion logic."""
        f = self.f

        def encode(key):
            return rank.encode(f.case, f.items[key]["settings"], f.profile)

        terminal = None
        if "rewrite_reserves_sha256" in f.case:
            terminal = [f.items[k]["rewrite_reserve"]["total_ns"] / NS for k in keys]
        rows = data.search(
            [encode(row["candidate"]) for row in f.rows],
            [row["margins"] for row in f.rows],
            [encode(k) for k in keys],
            successors=mask,
            card_seconds=[f.items[k]["card_seconds"] for k in keys],
            pass_costs=terminal,
        )
        return {keys[r["index"]]: r for r in rows}

    def compare(self, keys, mask):
        f = self.f
        oracle = self.scores(keys, mask)
        f.policy["full_lookahead"] = True
        step = f.select()
        self.assertIs(step["full_lookahead"], True)
        self.assertEqual(step["action"], "screen")
        graph = step["lookahead_graph"]
        edges = sum(map(sum, mask))
        self.assertIs(type(graph["candidates"]), int)
        self.assertIs(type(graph["directed_edges"]), int)
        self.assertEqual(graph["candidates"], len(keys))
        self.assertEqual(graph["directed_edges"], edges)
        self.assertEqual(step["method"], "two" if edges else "one")
        ranking = step["ranking"]
        self.assertEqual(len(ranking), min(12, len(keys)))
        self.assertEqual(len({v["candidate"] for v in ranking}), len(ranking))
        self.assertEqual(step["request"]["candidate"], ranking[0]["candidate"])
        rates = sorted((v[RATE] for v in oracle.values()), reverse=True)
        for trial, rate in zip(ranking, rates):
            predicted = oracle[trial["candidate"]]
            self.assertAlmostEqual(trial[RATE], rate, places=14)
            for name in (
                "one",
                "two",
                "continuation_probability",
                "pass_probability",
                "expected_card_seconds",
                RATE,
            ):
                self.assertAlmostEqual(trial[name], predicted[name], places=12)
        return step

    def all_pairs(self):
        # All these fixture layouts use four cards at 344.576 seconds per screen.
        self.assertEqual({v["card_seconds"] for v in self.f.items.values()}, {344.576})
        self.assertGreaterEqual(self.f.case["price"]["card_seconds"], 4 * 344.576)
        keys = [k for k in self.f.items if k not in self.seen]
        return self.compare(keys, [[i != j for j in keys] for i in keys])

    def test_weaker_marginal_is_a_profitable_missing_successor(self):
        outside = self.small_pool("6dd2ec7b", (1.15, 1.02))
        old = self.f.select()
        self.assertNotIn("full_lookahead", old)
        self.assertNotIn("lookahead_graph", old)
        self.assertEqual({x["candidate"][:8] for x in old["ranking"]}, POOL)
        best = old["ranking"][0]
        first = best["candidate"]
        self.assertEqual(first[:8], "e37d5d9f")
        self.assertAlmostEqual(best[RATE], 0.0003867048883337332, places=14)
        # Trying the omitted layout alone loses. Even ONE directional edge
        # from the retained winner to that layout beats the previous policy.
        pair = self.scores([first, outside], [[False, True], [False, False]])
        self.assertLess(pair[outside][RATE], best[RATE])
        self.assertGreater(pair[first][RATE], best[RATE])
        self.assertEqual(pair[first]["continuation_probability"], 0.15625)
        self.assertAlmostEqual(pair[first][RATE], 0.00041653595699909135, places=14)
        full = self.all_pairs()
        self.assertEqual(full["request"]["candidate"], first)
        self.assertAlmostEqual(full["ranking"][0][RATE], 0.0004175075329039014, places=14)

    def test_two_step_optimum_can_reverse_the_first_choice(self):
        outside = self.small_pool("cd3d20b8", (1.04, 1.29))
        old = self.f.select()
        self.assertEqual(old["request"]["candidate"][:8], "987eeafb")
        self.assertNotIn(outside, {r["candidate"] for r in old["ranking"]})
        self.assertAlmostEqual(old["ranking"][0][RATE], 0.0004684228479111431, places=14)
        full = self.all_pairs()
        self.assertEqual(full["request"]["candidate"], outside)
        self.assertAlmostEqual(full["ranking"][0][RATE], 0.0005163350513868252, places=14)

    def test_terminal_cost_can_make_only_one_direction_affordable(self):
        target = self.small_pool("6dd2ec7b", (1.15, 1.02))
        f = self.f
        f.case["rewrite_reserves_sha256"] = data.digest("synthetic terminal prices")
        # After two screens the balance is 1310.848. Every first draw can
        # finish, but only the target fits after an additional miss.
        limit = 621_696_000_000
        for key, item in f.items.items():
            item["rewrite_reserve"] = dict(total_ns=limit if key == target else limit + 1)
        keys = [k for k in f.items if k not in self.seen]
        self.compare(keys, [[i != j and j == target for j in keys] for i in keys])
        f.items[target]["rewrite_reserve"]["total_ns"] += 1
        single = self.compare(keys, [[False] * len(keys) for _ in keys])
        self.assertTrue(all(v["continuation_probability"] == 0 for v in single["ranking"]))

    def test_larger_pool_and_last_attempt_keep_all_eligible_marginals(self):
        self.assertEqual(len(self.f.items) - len(self.seen), 34)
        full = self.all_pairs()
        self.assertEqual(full["lookahead_graph"]["directed_edges"], 34 * 33)
        self.f.policy["budget"] = 3
        keys = [k for k in self.f.items if k not in self.seen]
        single = self.compare(keys, [[False] * len(keys) for _ in keys])
        self.assertEqual(single["remaining"], 1)
        self.assertTrue(all(v["one"] == v["two"] for v in single["ranking"]))

    def test_hard_veto_missing_reservation_and_unaffordable_completion_never_enter_graph(self):
        f = self.f
        f.case["rewrite_reserves_sha256"] = data.digest("synthetic price book")
        keys = [k for k in f.items if k not in self.seen]
        veto, missing, expensive = keys[:3]
        f.items[veto]["memory"].update(route="avoid", reasons=["verified failure"])
        for i, key in enumerate(keys):
            if key != missing:
                # Variable terminal prices. The remaining 31 candidates can
                # follow each other even at the largest of these prices.
                f.items[key]["rewrite_reserve"] = dict(total_ns=(100 + i * 10) * NS)
        f.items[expensive]["rewrite_reserve"]["total_ns"] = 966_272_000_001
        allowed = keys[3:]
        step = self.compare(allowed, [[i != j for j in allowed] for i in allowed])
        self.assertIn(veto, step["held"])
        self.assertIn(missing, step["held"])
        self.assertNotIn(expensive, {r["candidate"] for r in step["ranking"]})


if __name__ == "__main__":
    unittest.main()
