"""Check switch cost, then intervention scope, against small independent enumerations."""

from itertools import combinations
from pathlib import Path
import random
import sys
import unittest

import switch_transition_cases as fixtures

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    from switch_arch import build_architecture
    from switch_planner import cover
finally:
    sys.path.pop(0)


class CoverOrder(unittest.TestCase):
    def setUp(self):
        f = self.f = fixtures.TransitionTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.nodes = f.catalog["options"]["existing"]["covers"]

    def test_equal_cost_should_not_request_unneeded_operator_or_integration(self):
        f = self.f
        for a, b in (("a", "z"), ("z", "a")):
            f.catalog["options"] = {
                a: dict(mode="new", kind="operator", covers=self.nodes, cost=1),
                b: dict(mode="reuse", covers=self.nodes, cost=1),
            }
            result = f.route()
            self.assertEqual(result["action"], "profile_and_tune")
            self.assertEqual(result["integration_gaps"], [])
            self.assertEqual([x["name"] for x in result["selected"]], [b])

    def test_cost_includes_pair_fees_and_forbidden_pairs(self):
        f = self.f
        f.catalog["options"] = {
            "a-new": dict(mode="new", kind="operator", covers=self.nodes, cost=1),
            "b-framework": dict(mode="adapt", covers=self.nodes, cost=1),
            "y-config": dict(mode="adapt", kind="configuration", covers=self.nodes[:1], cost=0.5),
            "z-reuse": dict(mode="reuse", covers=self.nodes[1:], cost=0.25),
        }
        for fee, chosen in (
            (0.25, ["y-config", "z-reuse"]),
            (0.25000001, ["b-framework"]),
            (None, ["b-framework"]),
        ):
            f.catalog["interactions"] = [["y-config", "z-reuse", fee]]
            self.assertEqual([item["name"] for item in f.route()["selected"]], chosen)
        f.catalog["options"]["a-new"]["cost"] = 0.75
        self.assertEqual(f.route()["selected"][0]["name"], "a-new")

    def test_enumerated_exact_covers(self):
        f = self.f
        nodes = self.nodes
        randomizer = random.Random(921)
        # Compare *nodes* affected at each level, not the number of plugin packages.
        levels = [
            ("reuse", None),
            ("adapt", "configuration"),
            ("adapt", None),
            ("new", None),
            ("new", "operator"),
        ]
        for repeat in range(12):
            opts = {}
            kinds = {}
            for i, subset in enumerate([nodes, nodes[:1], nodes[1:], nodes[:2], nodes[2:], nodes]):
                key = str(i)
                kinds[key] = randomizer.randrange(len(levels))
                mode, kind = levels[kinds[key]]
                opts[key] = dict(mode=mode, kind=kind, cost=randomizer.randrange(3), covers=subset)
            interactions = [["1", "2", randomizer.choice([None, 1, 0])], ["3", "4", 0]]
            f.catalog.update(options=opts, interactions=interactions)
            choices = []

            def oracle(keys):
                if sorted(n for k in keys for n in opts[k]["covers"]) != sorted(nodes):
                    return None
                fees = [c for a, b, c in interactions if a in keys and b in keys]
                if None in fees:
                    return None
                cost = sum(opts[k]["cost"] for k in keys) + sum(fees)
                return (
                    cost,
                    *(
                        sum(len(opts[k]["covers"]) for k in keys if kinds[k] == j)
                        for j in (4, 3, 2, 1)
                    ),
                )

            for size in range(1, len(opts) + 1):
                for keys in combinations(opts, size):
                    value = oracle(keys)
                    if value is not None:
                        choices.append(value)
            graph = build_architecture(f.source, f.target, f.catalog)["graph"]
            plan = cover(**graph)
            with self.subTest(repeat=repeat):
                self.assertEqual(oracle(plan["selected"]), min(choices))
                self.assertEqual(plan["cost"], min(choices)[0])
