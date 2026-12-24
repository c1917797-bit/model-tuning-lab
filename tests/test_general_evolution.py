"""Offline controls. Never invoke a deployment or use a device."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import maintainer_evolution as engine
from pg.metric_learning import VERSION, analyze, check_transition, learn, report
from pg.observations import extract


def shop(run, text):
    return report("checkout", run, text)


A = shop("east", "Conversion improved from 10% to 11%.\nQueue time (lower is better) fell from 2 s to 1 s.")
B = shop("west", "| Metric | Baseline | Candidate |\n|---|---|---|\n"
         "| Conversion (higher is better) (%) | 12 | 8 |\n"
         "| Queue time (lower is better) (ms) | 800 | 500 |")


class ReadTests(unittest.TestCase):
    def test_chinese(self):
        pairs, issues = extract("订单转化率（越高越好）从10%升至15%；耗时（越低越好）由500ms降至0.3s")
        self.assertFalse(issues)
        self.assertEqual([(p.name, p.goal, p.before, p.after) for p in pairs],
                         [("订单转化率", "max", 10, 15), ("耗时", "min", .5, .3)])

    def test_new_direction_from_feedback(self):
        docs = [shop("a", "Churn improved from 5% to 4%"), shop("b", "Churn regressed from 3% to 6%")]
        graph, _ = learn(docs)
        self.assertEqual(analyze(shop("future", "churn 4% -> 6%"), graph)["action"], "risk")

    def test_no_guessing(self):
        self.assertFalse(learn([shop("x", "test 10 -> 11"), shop("y", "test 8 -> 9")])[0]["rules"])

    def test_opaque_or_inconsistent(self):
        for text in ("not throughput 8 -> 9", "预计耗时由2s到1s", "latency 2s -> 1kg",
                     "TPOT rose from 12 to 9 ms", "throughput improved from 9 to 4",
                     "成本(越低越好) -4 -> 10", "TPOT (higher is better) 1 -> 2",
                     "cost 2 -> 3\ncost 4 -> 7", "cost 2% -> 103%",
                     "Frozen Test scorer extracted A; reference A. Semantic correctness failed"):
            with self.subTest(text=text):
                self.assertTrue(shop("bad", text).issues)

    def test_code_and_commands_ignored(self):
        doc = shop("cmd", "\x60\x60\x60sh\nthroughput 1 -> 2\n\x60\x60\x60\n> throughput 2 -> 3\n$(touch foo) 5 -> 4")
        self.assertFalse(doc.pairs)

    def test_bad_population(self):
        for values in ("3/4|3/9", "3/4|5/4", "0/0|0/0"):
            self.assertTrue(shop("counts", "| 数据集 | G1正确/总数 | G2正确/总数 |\n|test|"+values+"|").issues)

    def test_budget(self):
        for text in ("x"*4097, "\x60\x60\x60\nmetric", "\0", "test 1 -> 2\n"*65):
            with self.assertRaises(ValueError):
                extract(text)


class EvolutionTests(unittest.TestCase):
    def setUp(self):
        self.graph, self.pending = learn([A, B])

    def test_generalize_and_do_not_compensate(self):
        self.assertEqual(len(self.graph["rules"]), 3)
        self.assertEqual(self.pending, [])
        test = shop("future", "conversion 20% -> 50%\nQueue time 300ms -> 600ms")
        result = analyze(test, self.graph)
        self.assertEqual(result["action"], "risk")
        self.assertEqual(sorted(t["gain_pct"] for t in result["trace"]), [-100, -100, 150])

    def test_unrelated_or_unclear(self):
        for doc in (report("other", "x", "conversion 10% -> 20%"),
                    shop("z", "conversion 0% -> 10%"), shop("u", "conversion 10ms -> 20ms"),
                    shop("k", "conversion (lower is better) 12% -> 10%")):
            self.assertEqual(analyze(doc, self.graph)["action"], "reconcile")

    def test_direction_drift_blocks_promotion(self):
        other = shop("third", "Conversion (lower is better) 20% -> 19%")
        candidate, pending = learn([A, B, other])
        self.assertTrue(pending)
        with self.assertRaises(ValueError):
            check_transition(self.graph, candidate)

    def test_modified_evidence_blocks_update(self):
        drift = copy.deepcopy(self.graph)
        next(iter(drift["rules"].values()))["support"]["east"]["sha256"] = "edited"
        with self.assertRaises(ValueError):
            check_transition(self.graph, drift)

    def test_single_or_copied(self):
        repeated = shop("alias", "# Different heading\nConversion improved from 10% to 11%")
        self.assertEqual(learn([A, repeated])[0]["rules"], {})
        with self.assertRaises(ValueError):
            learn([A, A])

    def test_idempotent(self):
        self.assertEqual(learn([B, A])[0], self.graph)
        self.assertFalse(engine.evolve([A, B], self.graph)[1]["changed"])

    def test_removal_or_side_effect(self):
        broken = copy.deepcopy(self.graph)
        next(iter(broken["rules"].values()))["op"] = "deploy"
        with self.assertRaises(ValueError):
            check_transition(self.graph, broken)

    def test_inbox_and_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "observations"
            root = directory / "power"
            root.mkdir(parents=True)
            (root/"a.log").write_text("Energy improved from 3 J to 2 J", "utf8")
            (root/"b.md").write_text("Energy regressed from 4 J to 5 J", "utf8")
            graph, data = engine.evolve(engine.incoming(directory), dict(schema=VERSION, rules={}))
            self.assertTrue(data["changed"])
            self.assertEqual([r["action"] for r in data["reports"]], ["review_gain", "risk"])
            path = Path(tmp) / "graph.json"
            engine.install(path, dict(schema=VERSION, rules={}), graph)
            self.assertEqual(json.loads(path.read_bytes()), graph)
            with self.assertRaises(ValueError):
                engine.install(path, self.graph, self.graph)
            self.assertEqual(json.loads(path.read_bytes()), graph)

    def test_existing_reports(self):
        docs = engine.historical()
        graph, result = engine.evolve(docs, dict(schema=VERSION, rules={}))
        self.assertEqual(len(graph["rules"]), 6)
        self.assertEqual(sum(len(d.pairs) for d in docs), 14)
        self.assertEqual([r["action"] for r in result["reports"]],
                         ["review_gain", "reconcile", "risk", "stop_scale", "risk"])
        self.assertEqual([obs["paper_route"] for r in result["reports"]
                          for obs in r["observations"] if "paper_route" in obs],
                         ["risk", "qualify", "qualify", "risk", "qualify"])
        self.assertFalse(result["deployment_approved"])

    def test_schedule_scope(self):
        path = ROOT / ".github/workflows/maintainer-evolution.yml"
        workflow = yaml.load(path.read_text("utf8"), Loader=yaml.BaseLoader)
        self.assertIn("schedule", workflow["on"])
        self.assertNotIn("pull_request_target", workflow["on"])
        self.assertEqual(workflow["permissions"], {"contents": "read"})
        job = workflow["jobs"]["publish"]
        self.assertEqual(job["needs"], "verify")
        self.assertIn("refs/heads/main", job["if"])
        self.assertIn("outputs.digest != ''", job["if"])
        steps = "\n".join(s.get("run", "") for s in job["steps"])
        self.assertIn("git add -- .agents/metric-graph.json", steps)
        self.assertNotIn("--force", steps)
        self.assertIn("HEAD:.agents/metric-graph.json", steps)
        self.assertIn('git rev-parse HEAD^', steps)

    def test_partial_reports_are_not_training_data(self):
        bad = shop("partial", "Conversion improved from 16% to 28%\nfoo 10 s -> 11 kg")
        self.assertTrue(bad.issues)
        self.assertEqual(learn([A, bad])[0]["rules"], {})
        self.assertEqual(analyze(bad, self.graph)["action"], "reconcile")
