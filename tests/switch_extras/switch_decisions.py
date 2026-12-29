import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tests")]
try:
    from test_switch_arch import ArchitectureFixture
    from switch_planner import plan, cover, transfer
    from switch_replay import replay
    from switch_feedback import feedback
finally:
    del sys.path[:2]


class ArchitectureSolverTest(ArchitectureFixture, unittest.TestCase):
    def test_exact_cover_with_interactions(self):
        self.assertEqual(cover(**self.result()["graph"])["cost"], 6)
        self.catalog["interactions"][-1][-1] = None
        self.assertEqual(cover(**self.result()["graph"])["selected"], ["combined"])


class TestSwitch(unittest.TestCase):
    def setUp(self):
        def read(name):
            return json.loads((ROOT/"configs"/name).read_text(encoding="utf-8-sig"))
        self.case = read("switch_demo.json")
        self.record = read("switch_feedback_demo.json")

    def test_graph(self):
        graph = self.case["graph"]
        self.assertEqual(cover(**graph)["cost"], 4)
        graph["interactions"].append(["fusion","state",None])
        self.assertEqual(cover(**graph)["cost"], 6)
        graph["nodes"].append("missing")
        with self.assertRaises(ValueError):
            cover(**graph)

    def test_search(self):
        first = plan(self.case)
        self.assertEqual(first, plan(self.case))
        for row in first["experiments"]:
            self.assertTrue(0 <= row["one"] <= row["two"] <= 1)
        self.assertFalse(first["deployment_permitted"])

    def test_transfer(self):
        for probes in ([], [-5,-4]):
            self.assertEqual(transfer([([1],2)], [1], probes, .2, 0)["route"], "review")

    def test_replay(self):
        result = replay()
        self.assertEqual(len(result["rows"]), 4)
        self.assertAlmostEqual(result["rows"]["b4s"]["rebuilt_pct"], 33.724411)
        self.assertGreaterEqual(len(result["rejected_or_failed"]), 4)

    def test_feedback(self):
        new = feedback(self.case, self.record)
        self.assertEqual(plan(new)["migration"]["route"], "review")
        self.assertLess(plan(new)["migration"]["posterior"], plan(self.case)["migration"]["posterior"])
        with self.assertRaises(ValueError):
            feedback(new, self.record)
        self.record["status"] = "failed"
        self.assertEqual(feedback(self.case, self.record)["gp"]["y"], self.case["gp"]["y"])
        self.record["scope"] = "other"
        with self.assertRaises(ValueError):
            feedback(self.case, self.record)
