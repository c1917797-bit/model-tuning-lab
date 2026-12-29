"""Counterexamples and exhaustive small-graph checks for offline path attribution."""

from itertools import combinations, product
from pathlib import Path
from random import Random
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    from switch_attribution import _critical
    from switch_chain_bounds import analyze


def event(name, kind, a, b, *deps, label=None):
    row = dict(id=name, kind=kind, start_ns=a, end_ns=b, deps=list(deps))
    if label is not None:
        row["label"] = label
    return row


def paths(rows):
    """Source-to-sink paths of the tiny topologically ordered oracle only."""
    prefixes = {}
    internal = set()
    for i, row in enumerate(rows):
        prefix = [part for dep in row["deps"] for part in prefixes[dep]]
        prefixes[row["id"]] = [p + [i] for p in (prefix or [[]])]
        internal.update(row["deps"])
    return [p for key, group in prefixes.items() if key not in internal for p in group]


def oracle(rows, routes, durations, field, key):
    total = [sum(durations[i] for i in p) for p in routes]
    score = [sum(durations[i] for i in p if rows[i].get(field) == key) for p in routes]
    length = max(total)
    tied = [s for t, s in zip(total, score) if t == length]
    return length, min(tied), max(tied), length - max(t - s for t, s in zip(total, score))


class ChainCases(unittest.TestCase):
    def test_id_and_parent_order_change_legacy_witness_only(self):
        a = event("a", "compute", 0, 100)
        b = event("b", "communication", 0, 100)
        first = [a, b]
        renamed = [dict(b, id="a"), dict(a, id="b")]

        def legacy(rows):
            _, chain = _critical(sorted(rows, key=lambda e: (e["end_ns"], e["id"])))
            return {e["kind"] for e in rows if e["id"] in chain}

        self.assertNotEqual(legacy(first), legacy(renamed))
        self.assertEqual(analyze(first, 100), analyze(renamed, 100))
        x = [a, b, event("c", "launch", 100, 105, "a", "b")]
        y = [a, b, event("c", "launch", 100, 105, "b", "a")]
        self.assertNotEqual(legacy(x), legacy(y))
        result = analyze(x, 105)
        self.assertEqual(result, analyze(y[::-1], 105))
        self.assertEqual(result["dominant"], "unknown")
        for key in ("compute", "communication"):
            item = result["by_kind"][key]
            self.assertEqual((item["min_ns"], item["max_ns"], item["removable_ns"]), (0, 100, 0))
        self.assertEqual(result["by_kind"]["launch"]["removable_ns"], 5)

    def test_mandatory_label_and_replacement_path(self):
        rows = [
            event("a", "compute", 0, 60, label="matmul"),
            event("b", "dma", 60, 100, "a"),
            event("c", "compute", 0, 70, label="matmul"),
            event("d", "host", 70, 100, "c"),
            event("e", "other", 0, 99, label="side"),
        ]
        result = analyze(rows, 100, labels=["matmul", "side", "absent"])
        self.assertEqual(result["dominant"], "compute")
        self.assertEqual(result["by_kind"]["compute"], result["by_label"]["matmul"])
        item = result["by_label"]["matmul"]
        self.assertEqual((item["min_ns"], item["max_ns"], item["removable_ns"]), (60, 70, 1))
        self.assertFalse(any(result["by_label"]["absent"].values()))
        uncertain = analyze(rows, 100, error_ns=1, labels=("matmul", "side"))
        self.assertEqual(uncertain["dominant"], "unknown")
        self.assertEqual(uncertain["by_label"]["side"]["upper_ns"], 100)
        self.assertEqual(uncertain["by_label"]["matmul"]["min_ns"], 60)
        self.assertEqual(uncertain["by_label"]["matmul"]["lower_ns"], 0)
        self.assertEqual(uncertain["by_label"]["matmul"]["removable_lower_ns"], 0)

    def test_error_tie_and_unknown_time(self):
        x = [event("a", "first", 0, 60), event("b", "second", 0, 58)]
        self.assertEqual(analyze(x, 60)["dominant"], "first")
        self.assertEqual(analyze(x, 60, error_ns=1)["dominant"], "unknown")
        self.assertEqual(analyze(x, 120)["dominant"], "unknown")
        same = [event("a", "first", 0, 30), event("b", "second", 50, 80, "a")]
        self.assertEqual(analyze(same, 80)["dominant"], "unknown")
        self.assertEqual(analyze(same, 80)["unattributed_ns"], 20)
        only = [dict(x[0], label=None)]
        self.assertEqual(analyze(only, 118, error_ns=1)["dominant"], "unknown")
        self.assertEqual(analyze(only, 117, error_ns=1)["dominant"], "first")
        self.assertEqual(analyze([], 22)["unattributed_ns"], 22)
        epoch = 2**59 + 13
        self.assertEqual(analyze([event("x", "k", 0, epoch)], epoch)["critical_ns"], epoch)

    def test_small_random_graphs_against_every_path(self):
        rnd = Random(87)
        for _ in range(75):
            rows = []
            for i in range(rnd.randint(2, 9)):
                deps = [r["id"] for r in rows if rnd.randrange(3) == 1]
                rows.append(
                    event(
                        str(i),
                        rnd.choice("abc"),
                        8 * i,
                        8 * i + rnd.randint(1, 8),
                        *deps,
                        label=rnd.choice(["p", "q", None]),
                    )
                )
            span = len(rows) * 8
            routes = paths(rows)
            dt = [r["end_ns"] - r["start_ns"] for r in rows]
            result = analyze(rnd.sample(rows, len(rows)), span, labels=["p", "q"])
            self.assertEqual(result["critical_ns"], _critical(rows)[0])
            for field in ("kind", "label"):
                for key, item in result["by_" + field].items():
                    length, lo, hi, saved = oracle(rows, routes, dt, field, key)
                    self.assertEqual(result["critical_ns"], length)
                    self.assertEqual((item["min_ns"], item["max_ns"]), (lo, hi))
                    self.assertEqual((item["lower_ns"], item["upper_ns"]), (lo, hi))
                    self.assertEqual(item["removable_lower_ns"], saved)
                    self.assertEqual(item["removable_ns"], saved)

    def test_error_bounds_contain_perturbed_critical_paths(self):
        rows = [
            event("a", "first", 0, 5, label="hot"),
            event("b", "second", 0, 4),
            event("c", "first", 6, 11, "a", "b", label="hot"),
            event("d", "second", 6, 10, "a", "b"),
            event("e", "first", 12, 21, "c", "d", label="hot"),
            event("f", "other", 0, 15),
        ]
        routes = paths(rows)
        result = analyze(rows, 22, error_ns=2, labels=["hot"])
        for i, j in combinations(range(len(rows)), 2):
            for da, db in product((-1, 0, 1), repeat=2):
                dt = [r["end_ns"] - r["start_ns"] for r in rows]
                dt[i] += da
                dt[j] += db
                for field in ("kind", "label"):
                    for key, item in result["by_" + field].items():
                        _, lo, hi, saved = oracle(rows, routes, dt, field, key)
                        self.assertLessEqual(item["lower_ns"], lo)
                        self.assertGreaterEqual(item["upper_ns"], hi)
                        self.assertLessEqual(item["removable_lower_ns"], saved)

    def test_many_labels_and_exponentially_many_ties(self):
        # 10,000 rows, 2**5000 equal-length paths, no path or label enumeration.
        rows = []
        prior = []
        for level in range(5000):
            level_ids = [str(2 * level), str(2 * level + 1)]
            for node, kind in zip(level_ids, ("a", "b")):
                rows.append(event(node, kind, level, level + 1, *prior, label="op" + node))
            prior = level_ids
        result = analyze(rows[::-1], 5000, labels=("op0", "op9999"))
        self.assertEqual(result["critical_ns"], 5000)
        self.assertEqual(set(result["by_label"]), {"op0", "op9999"})
        for label in result["by_label"].values():
            self.assertEqual((label["min_ns"], label["max_ns"]), (0, 1))
        self.assertEqual(result["by_kind"]["a"]["min_ns"], 0)
        self.assertEqual(result["by_kind"]["b"]["max_ns"], 5000)

    def test_invalid_graphs(self):
        a = event("a", "work", 0, 3)
        b = event("b", "work", 3, 10, "a")
        for bad in [
            None,
            [{}],
            [a, a],
            [b],
            [dict(a, deps=["a"])],
            [dict(a, deps=["b"]), b],
            [a, dict(b, deps=["a", "a"])],
            [a, dict(b, start_ns=2)],
            [a, dict(b, end_ns=11)],
            [dict(a, end_ns=0)],
            [dict(a, start_ns=-1)],
            [dict(a, start_ns=False)],
            [dict(a, end_ns=3.0)],
            [dict(a, kind=" ")],
            [dict(a, label=9)],
            [dict(a, id="")],
            [dict(a, deps="a")],
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                analyze(bad, 10)
        for bad in [True, -1, 0.1]:
            with self.assertRaises(ValueError):
                analyze([a], bad)
            with self.assertRaises(ValueError):
                analyze([a], 10, error_ns=bad)
        for bad in ["op", [""], [3], ["op", "op"], [str(k) for k in range(33)]]:
            with self.assertRaises(ValueError):
                analyze([a], 10, labels=bad)
