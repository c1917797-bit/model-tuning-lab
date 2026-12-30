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
    import switch_rewrite_dataset as dataset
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
        self.assertEqual(dataset.DATA, ROOT / DATASET)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), dataset.SHA256)
        self.assertEqual(
            hashlib.sha256(raw).hexdigest(),
            "a7a1c93be3a64843d2a4e316f39fbe1bd2c9d4bc7b8bb28776d121e0154b056e",
        )
        records = [json.loads(line) for line in raw.splitlines()]
        self.assertEqual(len(records), 357)
        self.assertEqual(len({r["question"] for r in records}), 335)
        self.assertTrue(all(r["answer"] == "" for r in records))

    def test_actual_planner_keeps_every_physical_line_at_each_fixed_width(self):
        # Use physical line numbers as opaque IDs. Do not copy prompts into failures.
        ids = list(range(1, len(dataset.DATA.read_bytes().splitlines()) + 1))
        primary, tail = dataset.schedule(ids)
        for section in (primary, tail):
            self.assertEqual([r["batch"] for r in section], [1, 5, 8, 16])
        for main, extra, pad in zip(primary, tail, (0, 3, 3, 11)):
            with self.subTest(batch=main["batch"]):
                for group in main["groups"] + extra["groups"]:
                    self.assertEqual(len(group), main["batch"])
                self.assertEqual([i for g in main["groups"] for i in g], ids[:320])
                self.assertEqual(extra["padding"], pad)
                self.assertEqual([i for g in extra["groups"] for i in g], ids[320:] + ids[:pad])

    def test_missing_or_reused_line_cannot_fill_the_matrix(self):
        ids = list(range(1, 358))
        for broken in (ids[:320], ids[:-1], ids[:-1] + [1], ids + [358]):
            with self.assertRaisesRegex(ValueError, "distinct physical"):
                dataset.schedule(broken)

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
