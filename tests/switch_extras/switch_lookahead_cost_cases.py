"""Compare priced acquisition with the same GP evaluated one legal candidate at a time."""

import unittest

import switch_budget_cases as data


class PricedCandidates(unittest.TestCase):
    def setUp(self):
        self.f = data.BudgetCases()
        self.f.setUp()
        self.f.case["price"]["card_seconds"] = 2000
        self.f.policy.update(objective=data.EFFICIENCY)

    def append_miss(self, key, scale):
        self.f.rows.append(
            dict(
                candidate=key,
                margins=[1 - scale, 1 - scale, 1 / scale - 1],
                hard_failures=[],
                evidence=data.digest(key),
                content_sha256=data.digest(scale),
                screening_pass=False,
            )
        )

    def single(self, floor=0):
        f = self.f
        seen = {r["candidate"] for r in f.rows}
        x = [
            data.rank.encode(f.case, f.items[r["candidate"]]["settings"], f.profile) for r in f.rows
        ]
        y = [r["margins"] for r in f.rows]
        budget = data.rank.switch_screen_budget.Budget(f.case, f.items, f.rows)
        for key, item in f.items.items():
            if key in seen or item["memory"]["route"] == "avoid":
                continue
            if (budget.reserved and "rewrite_reserve" not in item) or not budget.fits(item):
                continue
            q = data.rank.encode(f.case, item["settings"], f.profile)
            p = data.search(x, y, [q])[0]["one"]
            price = (budget.screen(item) + p * budget.terminal(item)) / 1e9
            yield p - floor * price, p / price, key

    def test_two_step_cannot_lose_to_any_feasible_stop_after_first_policy(self):
        alternative = max(rate for _, rate, _ in self.single())
        first = self.f.select()
        self.assertEqual(first["method"], "two")
        self.assertEqual(first["marginal_candidates"], len(self.f.items) - len(self.f.rows))
        self.assertIn(first["promoted_single"], [r["candidate"] for r in first["ranking"]])
        self.assertLessEqual(len(first["ranking"]), 12)
        self.assertGreaterEqual(first["ranking"][0][data.EFFICIENCY], alternative)

    def test_last_slot_does_not_stop_while_profitable_alternative_is_hidden(self):
        f = self.f
        f.seed_history(same_device_count=False)
        for row, s in zip(f.rows, (1.15, 1.02)):
            row.update(margins=[1 - s, 1 - s, 1 / s - 1])
        first = f.select()["ranking"][0]
        floor = first[data.EFFICIENCY]
        self.append_miss(first["candidate"], 1.33)
        net, _, _ = max(self.single(floor))
        self.assertGreater(net, 0)
        last = data.rank.select(
            f.case, f.items, f.profile, f.policy, f.rows, continuation_floor=floor
        )
        self.assertEqual(last["action"], "screen")
        self.assertEqual(last["method"], "one")
        self.assertAlmostEqual(last["ranking"][0]["continuation_value"], net)
        self.assertLessEqual(len(last["ranking"]), 12)

    def test_promoted_candidate_rechecks_winner_cost_and_failed_screen_overrun(self):
        f = self.f
        f.case["rewrite_reserves_sha256"] = data.digest("fixture")
        for item in f.items.values():
            item["rewrite_reserve"] = dict(total_ns=600 * 10**9)
        # 366.272 + 3 * 344.576 + 600 = 2000. One more ns removes every edge.
        f.rows[0]["screen_usage"] = dict(charged_ns=366_272_000_000)
        pair = f.select()
        self.assertEqual(pair["method"], "two")
        selected = pair["ranking"][0]
        self.assertEqual(selected["candidate"], pair["promoted_single"])
        self.assertGreater(selected["continuation_probability"], 0)
        self.assertAlmostEqual(
            selected["expected_card_seconds"],
            344.576 * (1 + selected["continuation_probability"])
            + 600 * selected["pass_probability"],
        )
        f.rows[0]["screen_usage"]["charged_ns"] += 1
        single = f.select()
        self.assertEqual(single["method"], "one")
        self.assertTrue(all(v["continuation_probability"] == 0 for v in single["ranking"]))
        self.assertAlmostEqual(
            single["ranking"][0][data.EFFICIENCY], max(rate for _, rate, _ in self.single())
        )

    def test_validation_price_and_hard_veto_survive_full_marginal_scan(self):
        f = self.f
        f.policy["budget"] = 3
        ordered = sorted(self.single(), reverse=True)
        f.case["rewrite_reserves_sha256"] = data.digest("fixture")
        self.assertGreater(len(ordered), 12)
        for i, (_, _, k) in enumerate(ordered):
            f.items[k]["rewrite_reserve"] = dict(total_ns=(100 + i) * 10**9)
        f.items[ordered[0][2]]["memory"].update(route="avoid", reasons=["failure"])
        f.items[ordered[1][2]].pop("rewrite_reserve")
        f.items[ordered[2][2]]["rewrite_reserve"]["total_ns"] = 2000 * 10**9
        best = max(rate for _, rate, _ in self.single())
        step = f.select()
        chosen = step["ranking"][0]
        self.assertAlmostEqual(chosen[data.EFFICIENCY], best)
        self.assertNotIn(chosen["candidate"], {k for _, _, k in ordered[:3]})
        self.assertAlmostEqual(
            chosen["expected_card_seconds"],
            chosen["card_seconds"] + chosen["one"] * chosen["rewrite_reserve"]["total_ns"] / 1e9,
        )
