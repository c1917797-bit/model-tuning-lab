"""Keep the designated workload in verify_main without requiring an ML stack."""

import hashlib
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import check_skill_acceptance as routing
    import skill_evolution
finally:
    sys.path.pop(0)


DATASET = "benchmarks/query_rewrite/query_rewrite.jsonl"
BENCHMARK = "ascend-benchmark-evidence"
LOOP = "ascend-inference-tuning-loop"


class SwitchRewriteContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = routing.catalog()
        cls.rules = json.loads((ROOT / skill_evolution.POLICY).read_bytes())["rules"]

    def test_original_workload_is_present_and_unmodified(self):
        # Pin independently of the planner. Never log the prompt contents.
        raw = (ROOT / DATASET).read_bytes()
        self.assertEqual(
            hashlib.sha256(raw).hexdigest(),
            "a7a1c93be3a64843d2a4e316f39fbe1bd2c9d4bc7b8bb28776d121e0154b056e",
        )
        records = [json.loads(line) for line in raw.splitlines()]
        self.assertEqual(len(records), 357)
        self.assertEqual(len({r["question"] for r in records}), 335)
        self.assertTrue(all(r["answer"] == "" for r in records))

    def test_both_maintainers_keep_the_paired_protocol(self):
        for name in (BENCHMARK, LOOP):
            path = ROOT / self.catalog[name]["path"] / "SKILL.md"
            text = path.read_text(encoding="utf-8")
            self.assertIn("benchmarks/query_rewrite/README.md", text, name)
            for item in (
                "query_rewrite.jsonl",
                "1, 5, 8, 16",
                "357",
                "320",
                "37",
                "joint rewrite inspect",
                "joint rewrite report",
            ):
                self.assertIn(item, text, name)
        text = (ROOT / "docs/SWITCH_GOAL.md").read_text(encoding="utf-8")
        goal = text.split("~~~text\n/goal ", 1)[1].split("\n~~~", 1)[0]
        self.assertIn(DATASET, goal)
        self.assertIn("固定 Batch 1、5、8、16", goal)
        self.assertIn("在线并发 1、5、8、16", goal)

    def test_performance_requests_reach_both_entry_points(self):
        for task in (
            "用我给定的数据集进行性能测试",
            "用我给定的数据集做性能测试",
            "换模后跑固定 Batch 1/5/8/16",
            "模型切换后跑固定 Batch 1、5、8、16",
            "每次换模性能验收",
        ):
            with self.subTest(task=task):
                advice = skill_evolution.match(self.rules, task, "reuse")
                self.assertEqual([a["id"] for a in advice], ["switch-first"])
                self.assertEqual(advice[0]["skill"], LOOP)
                for item in ("query_rewrite.jsonl", "1、5、8、16", "357"):
                    self.assertIn(item, advice[0]["action"])
                for path in (DATASET, "docs/SWITCH_GOAL.md", "scripts/switch_loop.py"):
                    self.assertIn(BENCHMARK, routing.select(self.catalog, task, path), path)

    def test_other_requests_do_not_select_fixed_batch_measurement(self):
        for task in (
            "用我给定的数据集做精度测试",
            "给定的数据集做分词检查",
            "解释固定 Batch 1/5/8/16",
            "只跑在线并发 1、5、8、16",
        ):
            with self.subTest(task=task):
                self.assertNotIn(BENCHMARK, routing.select(self.catalog, task, DATASET))
                self.assertNotIn(
                    "switch-first",
                    [a["id"] for a in skill_evolution.match(self.rules, task, "reuse")],
                )
