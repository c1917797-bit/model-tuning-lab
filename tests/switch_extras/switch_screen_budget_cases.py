"""Exact conditional-policy and card-time checks. No execution or device receipts."""

from fractions import Fraction
from itertools import product
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    import switch_planner as planner
    from switch_screen_budget import Budget, NS
    from switch_trial import digest
finally:
    sys.path.pop(0)


def _case(seconds):
    return dict(price=dict(card_seconds=seconds), rewrite_reserves_sha256=digest("fixture"))


def _item(key, screen_ns, validation_ns):
    return dict(
        candidate=key, card_seconds=screen_ns / NS, rewrite_reserve=dict(total_ns=validation_ns)
    )


class ValidationBudget(unittest.TestCase):
    def test_limit_rounds_down_charges_round_up_and_one_ns_matters(self):
        trial = _item("a", NS, 1)
        exact = Budget(_case(1.000000001), {}, [])
        self.assertTrue(exact.fits(trial))
        self.assertFalse(Budget(_case(1.0000000009), {}, []).fits(trial))
        fractional = dict(trial, card_seconds=1.0000000001)
        self.assertEqual(exact.screen(fractional), NS + 1)
        self.assertFalse(exact.fits(fractional))
        self.assertTrue(Budget(_case(1.000000002), {}, []).fits(fractional))
        # A miss consumes its screen, and zero of its terminal charge.
        used = dict(candidate="a", screen_usage=dict(charged_ns=NS + 1))
        b = Budget(_case(2.000000001), {"a": trial}, [used])
        self.assertEqual(b.left, NS)
        self.assertFalse(b.fits(_item("b", NS, 1)))
        self.assertTrue(b.fits(_item("b", NS - 1, 1)))

    def test_exact_carry_above_binary64_integer_resolution_and_overrun(self):
        exact = 2**53 + 1
        case = _case(exact / NS)
        case["price"]["remaining_card_ns"] = exact
        self.assertEqual(Budget(case, {}, []).limit, exact)
        case["price"]["remaining_card_ns"] += NS
        with self.assertRaises(ValueError):
            Budget(case, {}, [])
        a = _item("a", 9, 1)
        row = dict(candidate="a", screen_usage=dict(charged_ns=11))
        b = Budget(_case(1e-8), {"a": a}, [row])
        self.assertEqual(
            (b.left, b.summary()["remaining_ns"], b.summary()["overrun_ns"]), (-1, 0, 1)
        )
        self.assertFalse(b.fits(a))
        for value in (8, True, 9.0):
            row["screen_usage"]["charged_ns"] = value
            with self.assertRaises(ValueError):
                Budget(_case(1e-8), {"a": a}, [row])

    def test_only_winner_is_validated_and_direction_controls_gp_lookahead(self):
        b = Budget(_case(10), {}, [])
        items = [_item("a", 4 * NS, 6 * NS), _item("b", 4 * NS, 2 * NS)]
        self.assertTrue(all(b.fits(i) for i in items))
        edges = [[i is not j and b.fits(i, j) for j in items] for i in items]
        self.assertEqual(edges, [[False, True], [False, False]])
        # Independent three-dimensional zero-mean draws give exactly 1/8 at either point.
        rows = planner.search(
            [[-1], [1]],
            [[0] * 3] * 2,
            [[-200], [200]],
            successors=edges,
            card_seconds=[b.screen(i) / NS for i in items],
            pass_costs=[b.terminal(i) / NS for i in items],
        )
        a, other = sorted(rows, key=lambda r: r["index"])
        self.assertEqual(a["continuation_probability"], 7 / 8)
        self.assertEqual(a["pass_probability"], 15 / 64)
        self.assertEqual(a["expected_card_seconds"], 4 + 6 / 8 + (7 / 8) * (4 + 2 / 8))
        self.assertEqual(other["continuation_probability"], 0)
        self.assertEqual(other["one"], other["two"])
        self.assertEqual(other["expected_card_seconds"], 4 + 2 / 8)
        self.assertEqual(rows[0]["index"], 1)

    def test_shortlist_does_not_drop_the_only_affordable_first_move_or_its_successor(self):
        b = Budget(_case(10 / NS), {}, [])
        # The useful first trial has the highest completion cost but cheapest screen.
        ordered = [_item(i, 6, 4) for i in range(13)]
        ordered += [_item("first", 1, 9), _item("next", 6, 1), _item("backup", 7, 1)]
        self.assertTrue(all(b.fits(i) for i in ordered))
        for efficient in (False, True):
            kept = b.shortlist(ordered, 2, efficient)
            self.assertEqual(len({x["candidate"] for x in kept}), 12)
            feasible = [
                (x["candidate"], y["candidate"])
                for x, y in product(kept, repeat=2)
                if x is not y and b.fits(x, y)
            ]
            self.assertEqual(set(feasible), {("first", "next"), ("first", "backup")})
        self.assertIn(ordered[-2], b.shortlist(ordered, 1, True))

    def test_every_retained_first_keeps_at_least_one_affordable_second_if_available(self):
        rng = random.Random(729)
        budget = Budget(_case(100 / NS), {}, [])
        for _ in range(40):
            items = []
            for i in range(25):
                price = rng.randint(1, 99)
                items.append(_item(i, price, rng.randint(1, 100 - price)))
            kept = budget.shortlist(items, 2, True)
            for x in kept:
                # Direct total, independent of Budget.fits and completion sorting.
                def legal(y):
                    return x is not y and (
                        round((x["card_seconds"] + y["card_seconds"]) * NS)
                        + y["rewrite_reserve"]["total_ns"]
                        <= 100
                    )

                self.assertEqual(any(map(legal, items)), any(map(legal, kept)))


class ValidationEfficiency(unittest.TestCase):
    def test_random_small_conditional_policies_match_exhaustive_exact_expectations(self):
        rng = random.Random(7219)
        for _ in range(48):
            success = [bool(rng.randrange(2)) for _ in range(4)]
            screen, terminal = rng.randint(1, 7), rng.randint(0, 40)
            candidates = [
                (rng.randint(1, 7), [rng.randint(0, 8) for _ in success], rng.randint(0, 40))
                for _ in range(3)
            ]
            # Enumerate stop or one successor independently after each failed draw.
            # Costs and probabilities in eighths keep comparison exact even on ties.
            choices = []
            for i, passed in enumerate(success):
                if passed:
                    choices.append([(8, 8 * terminal, 0)])
                else:
                    choices.append(
                        [(0, 0, 0)] + [(p[i], 8 * c + p[i] * v, 1) for c, p, v in candidates]
                    )
            policies = set()
            for choices_for_draws in product(*choices):
                p, c, k = map(sum, zip(*choices_for_draws))
                c += 32 * screen
                policies.add((Fraction(p, c), p / 32, c / 32, k / 4))
            optimum = max(r[0] for r in policies)
            result = planner._efficiency(
                success,
                screen,
                [(c, [a / 8 for a in p], v) for c, p, v in candidates],
                first_pass_cost=terminal,
            )
            self.assertAlmostEqual(result[planner.EFFICIENCY], float(optimum), places=13)
            self.assertIn(
                (
                    optimum,
                    result["pass_probability"],
                    result["expected_card_seconds"],
                    result["continuation_probability"],
                ),
                policies,
            )

    def test_success_or_efficiency_tie_never_triggers_a_second_screen(self):
        result = planner._efficiency([True, False], 1, [(1, [1, 0.5], 2)], first_pass_cost=2)
        self.assertEqual(result["continuation_probability"], 0)
        self.assertEqual(result["pass_probability"], 0.5)
        self.assertEqual(result["expected_card_seconds"], 2)
        self.assertEqual(result[planner.EFFICIENCY], 0.25)

    def test_unpriced_compatibility_and_invalid_terminal_charges(self):
        args = [[-1], [1]], [[0] * 3] * 2, [[-2], [2]]
        options = dict(successors=[[False, True], [True, False]], card_seconds=[1, 2])
        self.assertEqual(
            planner.search(*args, **options), planner.search(*args, **options, pass_costs=[0, 0])
        )
        for invalid in ([0], [1, -1], [1, True], [1, float("inf")], [1, float("nan")]):
            with self.assertRaises(ValueError):
                planner.search(*args, **options, pass_costs=invalid)
        with self.assertRaises(ValueError):
            planner.search(*args, pass_costs=[1, 2])


if __name__ == "__main__":
    unittest.main()
