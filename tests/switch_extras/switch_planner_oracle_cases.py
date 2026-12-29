"""Cross-check the cover objective against a small independent subset enumeration."""

from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    from switch_graph import analyze
    from switch_planner import cover
finally:
    sys.path.pop(0)


def _score(graph, selected):
    options = graph["options"]
    if sorted(x for k in selected for x in options[k][0]) != sorted(graph["nodes"]):
        return None
    fees = [f for a, b, f in graph["interactions"] if a in selected and b in selected]
    if None in fees:
        return None
    prices = [options[k][1] for k in selected] + fees
    hours = sum(Fraction(str(x)) for x in prices)
    change = graph.get("intervention", {})
    return (
        hours,
        *(sum(len(options[k][0]) for k in selected if change.get(k) == i) for i in (4, 3, 2, 1)),
    )


class PlannerOracle(unittest.TestCase):
    def assert_optimal(self, graph):
        valid = []
        for flags in product((False, True), repeat=len(graph["options"])):
            keys = [k for k, selected in zip(graph["options"], flags) if selected]
            result = _score(graph, keys)
            if result is not None:
                valid.append(result)
        if not valid:
            with self.assertRaisesRegex(ValueError, "no verified feasible cover"):
                cover(**graph)
            return
        answer = cover(**graph)
        self.assertEqual(_score(graph, answer["selected"]), min(valid))
        self.assertEqual(answer["cost"], float(min(valid)[0]))

    def test_strictly_cheaper_even_when_the_rounded_solver_preferred_reuse(self):
        for delta in (1e-8, 1e-12, 2.220446049250313e-16):
            graph = dict(
                nodes=["x"],
                options={"a-reuse": [["x"], 1 + delta], "b-new": [["x"], 1]},
                interactions=[],
                intervention={"a-reuse": 0, "b-new": 4},
            )
            with self.subTest(delta=delta):
                self.assert_optimal(graph)
                self.assert_optimal({k: v for k, v in graph.items() if k != "intervention"})

    def test_pair_fee_across_a_decimal_carry_including_ties(self):
        opts = {
            "existing": [["cache"], 0.19],
            "settings": [["graph"], 0.08],
            "framework": [["graph", "cache"], 0.3],
            "operator": [["graph", "cache"], 0.3],
        }
        tiers = dict(existing=0, settings=1, framework=2, operator=4)
        for fee in (None, 0.03, 0.03000000000000001, 0.029999999999999995):
            with self.subTest(fee=fee):
                self.assert_optimal(
                    dict(
                        nodes=["graph", "cache"],
                        options=opts,
                        intervention=tiers,
                        interactions=[["settings", "existing", fee]],
                    )
                )

    def test_reviewed_forward_order_does_not_decide_whether_to_generate_an_operator(self):
        folder = ROOT / "examples/switch_graph"
        catalog = json.loads((folder / "catalog.json").read_text(encoding="utf-8"))
        # Original reviewed example plus one illustrative equal-cost implementation.
        # The existing call is priced 1.25, generation costs 1 plus the pair fee.
        options = catalog["options"]
        options["existing"] = dict(options["fuse"], mode="reuse", cost=1.25)
        for order in (list(options), list(reversed(options))):
            catalog["options"] = {k: options[k] for k in order}
            for fee, chosen, total in (
                (0.25, "existing", 4.25),
                (0.24, "fuse", 4.24),
                (None, "existing", 4.25),
            ):
                catalog["interactions"] = [["fuse", "down", fee]]
                with self.subTest(order=order, fee=fee):
                    answer = analyze(folder / "modeling.py", catalog)
                    self.assertIn(chosen + "@n3", answer["plan"]["selected"])
                    self.assertEqual(answer["plan"]["cost"], total)
                    self.assertEqual(len(answer["generation_tasks"]), int(chosen == "fuse"))

    def test_exact_oracle_on_fractional_calibration_and_constrained_pairs(self):
        rng = random.Random(137)
        parts = (["x"], ["y"], ["z"], ["x", "y"], ["y", "z"], ["x", "y", "z"], ["z"])
        for i in range(34):
            prices = (0, 0.1, 0.2, 0.3, 1 / 3, 0.29999999999999993, 0.30000000000000004, 1000)
            opts = {str(k): [part, rng.choice(prices)] for k, part in enumerate(parts)}
            graph = dict(
                nodes=["x", "y", "z"],
                options=opts,
                interactions=[
                    [a, b, rng.choice((None, *prices))]
                    for a, b in (("0", "1"), ("1", "2"), ("0", "4"), ("3", "6"))
                ],
                intervention={key: rng.randrange(5) for key in opts},
            )
            with self.subTest(case=i):
                self.assert_optimal(graph)

    def test_best_prefix_can_lose_after_adding_the_low_digit_of_two_choices(self):
        # At radix 4096 the first pair has high digit 1, the second has two
        # zero high digits. Their actual prices are 4096 and 8190 respectively.
        self.assert_optimal(
            dict(
                nodes=["x", "y"],
                options={"a": [["x"], 0], "b": [["y"], 0], "c": [["x"], 4095], "d": [["y"], 4095]},
                interactions=[["a", "b", 4096], ["a", "d", None], ["b", "c", None]],
            )
        )

    def test_interactions_can_make_a_graph_infeasible(self):
        self.assert_optimal(
            dict(
                nodes=["x", "y"],
                options={"a": [["x"], 0], "b": [["y"], 1]},
                interactions=[["a", "b", None]],
            )
        )

    def test_many_independent_equal_price_branches(self):
        # 2**48 feasible covers. This test checks a known optimum without
        # running the small-subset oracle or materializing those covers.
        nodes = ["anchor"] + [str(i) for i in range(48)]
        options = {"anchor": [["anchor"], 1]}
        levels = {"anchor": 2}
        fees = []
        for node in nodes[1:]:
            options["keep" + node] = [[node], 1.25]
            options["new" + node] = [[node], 1]
            levels["keep" + node] = 0
            levels["new" + node] = 4
            fees.append(["new" + node, "anchor", 0.25])
        answer = cover(nodes, options, fees, intervention=levels)
        self.assertEqual(answer["cost"], 61)
        self.assertEqual(set(answer["selected"]), {"anchor", *("keep" + n for n in nodes[1:])})


if __name__ == "__main__":
    unittest.main()
