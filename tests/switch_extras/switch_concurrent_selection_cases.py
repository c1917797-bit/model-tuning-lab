"""Synthetic card-ns only. Independent serving is reserved once, never a screen charge."""

import unittest

import switch_budget_cases as data

budget = data.rank.switch_screen_budget
risk = data.rank.risk
NS = budget.NS


def quote(fixed, serving):
    return dict(
        total_ns=fixed,
        concurrent_reserve_ns=serving,
        concurrent_review_sha256=data.digest("independent matrix"),
    )


def account(limit):
    case = dict(
        price=dict(card_seconds=limit / NS, remaining_card_ns=limit),
        rewrite_reserves_sha256=data.digest("fixed and independent"),
    )
    return budget.Budget(case, {}, [])


class ConcurrentSelection(unittest.TestCase):
    def test_exact_card_nanoseconds_and_unfunded_final_session(self):
        fixed, service = 2**55, 48 * 90 * 8 * NS
        item = dict(candidate="A", card_seconds=1, rewrite_reserve=quote(fixed, service))
        limit = fixed + service + NS
        self.assertTrue(account(limit).fits(item))
        self.assertFalse(account(limit - 1).fits(item))
        self.assertEqual(account(limit).summary()["spent_ns"], 0)
        self.assertEqual(budget.terminal_ns(item["rewrite_reserve"]), fixed + service)
        self.assertEqual(budget.terminal_ns(dict(total_ns=fixed)), fixed)

    def test_review_and_positive_charge_must_travel_together(self):
        valid = quote(5, 7)
        malformed = [dict(total_ns=5, concurrent_reserve_ns=7)]
        malformed.append(
            dict(total_ns=5, concurrent_review_sha256=valid["concurrent_review_sha256"])
        )
        for field in ("total_ns", "concurrent_reserve_ns"):
            malformed.extend(dict(valid, **{field: v}) for v in (0, -1, True, 7.0, "7", None))
        malformed.extend(dict(valid, concurrent_review_sha256=v) for v in (None, "0" * 64, "x", 3))
        for row in malformed:
            with self.subTest(quote=row), self.assertRaises(ValueError):
                account(100).terminal(dict(rewrite_reserve=row))

    def fixture(self):
        f = data.BudgetCases()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.case["price"]["card_seconds"] = 2000
        f.case["rewrite_reserves_sha256"] = data.digest("paired quotes")
        f.policy.update(objective=data.rank.EFFICIENCY, full_lookahead=True)
        paid = {r["candidate"] for r in f.rows}
        a, b = [k for k in f.items if k not in paid][:2]
        f.items = {k: v for k, v in f.items.items() if k in paid | {a, b}}
        self.assertEqual({budget.quote_ns(v) for v in f.items.values()}, {344_576_000_000})
        # Two paid screens and two possible future screens leave exactly this much.
        for k, item in f.items.items():
            item["rewrite_reserve"] = quote(100 * NS, 521_696_000_000 + int(k != b))
        return f, a, b

    def test_directed_gp_only_reserves_the_successful_branch(self):
        f, a, b = self.fixture()
        step = f.select()
        self.assertEqual(step["screen_budget"]["spent_ns"], 689_152_000_000)
        self.assertEqual(step["method"], "two")
        graph = step["lookahead_graph"]
        self.assertEqual(graph["directed_edges"], 1)
        nodes = [
            dict(
                candidate=k,
                screen_ns=344_576_000_000,
                terminal_ns=621_696_000_000 + int(k != b),
                after_miss=[b] if k == a else [],
            )
            for k in sorted([a, b])
        ]
        self.assertEqual(graph["graph_sha256"], data.digest(nodes))
        self.assertEqual(
            step["request"]["rewrite_reserve_sha256"], data.digest(step["rewrite_validation"])
        )
        f.items[b]["rewrite_reserve"]["concurrent_reserve_ns"] += 1
        single = f.select()
        self.assertEqual(single["method"], "one")
        self.assertEqual(single["lookahead_graph"]["directed_edges"], 0)
        for row in single["ranking"]:
            self.assertAlmostEqual(
                row["expected_card_seconds"], 344.576 + row["one"] * 621.696000001
            )

    def test_winner_deficit_counts_matrix_without_changing_fixed_total(self):
        f, _, _ = self.fixture()
        f.rows[-1]["screening_pass"] = True
        winner = f.items[f.rows[-1]["candidate"]]
        winner["rewrite_reserve"] = quote(100 * NS, 1_210_848_000_000)
        self.assertEqual(f.select()["action"], "screening_pass")
        winner["rewrite_reserve"]["concurrent_reserve_ns"] += 1
        result = f.select()
        self.assertEqual(result["action"], "budget_review")
        self.assertEqual(result["rewrite_validation"]["deficit_ns"], 1)
        self.assertEqual(result["rewrite_validation"]["total_ns"], 100 * NS)

    def test_historical_shadow_does_not_consume_the_matrix(self):
        item = dict(settings=dict(tp=2), card_seconds=5 / NS)
        rows = [dict(candidate="prior", screen_usage=dict(quoted_ns=5, charged_ns=5))]
        forecast = risk.Forecasts(8000, {"prior": item}, rows, dict(charged_ns=[6])).shadow(item)
        step = dict(
            request=dict(step=1, candidate="A"),
            screen_budget=dict(remaining_ns=15),
            rewrite_validation=quote(7, 3),
        )
        record = risk.compare(step, forecast, 5, failure_ns=1)
        self.assertEqual(record["affordable_ns"], 5)
        audit = risk.report([record], 8000, False)
        self.assertEqual(audit["fixed"]["admitted_shortfalls"], 1)
        self.assertEqual(audit["risk"]["would_defer"], 1)
        self.assertEqual(audit["regime"]["would_defer"], 1)
        self.assertEqual(audit["total_paid_ns"], 6)
        step["screen_budget"]["remaining_ns"] -= 1
        with self.assertRaises(ValueError):
            risk.compare(step, forecast, 5)


if __name__ == "__main__":
    unittest.main()
