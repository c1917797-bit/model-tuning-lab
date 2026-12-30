"""Keep the designated workload in verify_main without requiring an ML stack."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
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
GUIDES = ("docs/RUNBOOK.md", "docs/QWEN_MODEL_SWITCH_TESTING_LESSONS.md")


class SwitchRewriteContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = routing.catalog()
        cls.rules = json.loads((ROOT / skill_evolution.POLICY).read_bytes())["rules"]

    def test_real_inspect_works_without_optional_packages_and_keeps_the_file_pin(self):
        def run(*options, isolated=True):
            return subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-X",
                    "utf8",
                    *(["-S", "-E"] if isolated else []),
                    "scripts/switch_loop.py",
                    "joint",
                    "rewrite",
                    *options,
                    "inspect",
                ],
                cwd=ROOT,
                capture_output=True,
                timeout=30,
            )

        minimal = run()
        self.assertEqual(minimal.returncode, 0)
        regular = run(isolated=False)
        self.assertEqual(regular.returncode, 0)
        self.assertEqual(minimal.stdout, regular.stdout)
        data = json.loads(minimal.stdout)
        self.assertEqual(data["dataset_sha256"], dataset.SHA256)
        self.assertEqual(
            data["workload_sha256"],
            "9d306bff5f2273b8cfe6ef176a93251fe71b9d3f58a1bb7f35fa18c6c356da01",
        )
        self.assertEqual((data["rows"], data["distinct"]), (357, 335))
        self.assertFalse(data["timing_measured"] or data["device_requested"])
        self.assertEqual([r["batch"] for r in data["fixed_batch_matrix"]], [1, 5, 8, 16])
        for row in data["fixed_batch_matrix"]:
            self.assertEqual((row["required_main"], row["required_tail"]), (320, 37))
            for arm in ("new_native", "old_best"):
                self.assertEqual(row[arm], {"status": "unmeasured"})
        invalid = run("--dataset", "README.md")
        self.assertNotEqual(invalid.returncode, 0)
        self.assertEqual(invalid.stdout, b"")
        self.assertIn(b"SHA256 mismatch", invalid.stderr)

    def test_isolated_inventory_rejects_normalized_or_shortened_copy_with_same_name(self):
        raw = dataset.DATA.read_bytes()
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / dataset.DATA.name
            command = [
                sys.executable,
                "-B",
                "-S",
                "-E",
                "-X",
                "utf8",
                str(ROOT / "scripts/switch_loop.py"),
                "joint",
                "rewrite",
                "--dataset=" + str(copy),
                "inspect",
            ]
            copy.write_bytes(raw)
            result = subprocess.run(
                command, cwd=folder, capture_output=True, check=True, timeout=30
            )
            self.assertEqual(json.loads(result.stdout), dataset.inspect())
            for corrupted in (raw.replace(b"\r\n", b"\n"), raw[1:], raw[:-1], raw + b"\n"):
                copy.write_bytes(corrupted)
                result = subprocess.run(command, cwd=folder, capture_output=True, timeout=30)
                self.assertEqual(result.returncode, 2)
                self.assertFalse(result.stdout)
                self.assertIn(b"SHA256 mismatch", result.stderr)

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

    def test_one_tokenizer_cannot_collapse_different_original_requests(self):
        # Use the actual repeat pattern with synthetic, opaque sequence IDs.
        prompts = {
            i: hashlib.sha256(json.loads(line)["question"].encode()).hexdigest()
            for i, line in enumerate(dataset.DATA.read_bytes().splitlines(), 1)
        }
        requests = {
            i: dict(input_tokens=32, input_ids_sha256=hashlib.sha256(text.encode()).hexdigest())
            for i, text in prompts.items()
        }
        dataset.check_token_bindings(prompts, requests)
        self.assertEqual(len({r["input_ids_sha256"] for r in requests.values()}), 335)
        collapsed = dict.fromkeys(prompts, requests[1])
        with self.assertRaisesRegex(ValueError, "token sequence"):
            dataset.check_token_bindings(prompts, collapsed)
        counts = Counter(prompts.values())
        repeated = next(i for i, text in prompts.items() if counts[text] > 1)
        requests[repeated]["input_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "duplicate prompt"):
            dataset.check_token_bindings(prompts, requests)

    def test_handoff_and_previous_concurrency_guide_point_to_current_fixed_batches(self):
        for path in GUIDES:
            text = (ROOT / path).read_text(encoding="utf-8").split("## ", 1)[0].lower()
            for term in (
                "../benchmarks/query_rewrite/README.md",
                "query_rewrite.jsonl",
                "fixed batch",
                "1, 5, 8, 16",
                "357",
                "320",
                "37",
                "joint rewrite inspect",
                "joint rewrite report",
                "online concurrency",
            ):
                self.assertIn(term.lower(), text, path)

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

    def test_performance_optimizer_keeps_the_workload_after_a_fallback(self):
        ref = "ascend-performance-optimization/references/optimization-contract.md"
        text = (ROOT / ".agents/skills" / ref).read_text(encoding="utf-8")
        for term in (
            "benchmarks/query_rewrite/README.md",
            "query_rewrite.jsonl",
            "fixed Batch 1, 5, 8, 16",
            "357 physical rows",
            "320 primary rows",
            "37 supplemental rows",
            "new_native",
            "old_best",
            "joint rewrite inspect",
            "joint rewrite report",
        ):
            self.assertIn(term, text)
        loop = ROOT / self.catalog[LOOP]["path"] / "references/switch-p0.md"
        self.assertIn(ref, loop.read_text(encoding="utf-8"))
        for task in (
            "算子回退后用我给定的数据集进行性能测试",
            "用 query_rewrite 验证换模后 Batch 1/5/8/16",
        ):
            self.assertIn(BENCHMARK, routing.select(self.catalog, task, ".agents/skills/" + ref))

    def test_performance_requests_reach_both_entry_points(self):
        for task in (
            "用我给定的数据集进行性能测试这个要求也沉淀到我的维护者skill的代码仓中",
            "给定数据集的性能测试沉淀到维护者 Skill 代码仓中",
            "复核我给定的数据集的性能测试结果",
            "用给定数据集进行性能测试",
            "用给定数据集做性能测试",
            "用给定数据集测性能",
            "审核指定数据集的性能测试",
            "用指定的数据集进行性能测试",
            "算子回退后用我给定的数据集进行性能测试",
            "用 query_rewrite 验证换模后 Batch 1/5/8/16",
            "用 query_rewrite 验证换模后固定 Batch 1、5、8、16",
            "用 query_rewrite 跑换模后四档",
            "用我给定的数据集进行性能测试",
            "用我给定的数据集做性能测试",
            "换模后跑固定 Batch 1/5/8/16",
            "模型切换后跑固定 Batch 1、5、8、16",
            "每次换模性能验收",
            "用我给的数据集进行性能测试",
            "用我给的数据集做性能测试",
            "用query_rewrite测换模后固定批量1/5/8/16",
            "模型切换验证必须用给定 query_rewrite 数据集，固定 Batch 1/5/8/16",
            "用 query_rewrite 测性能",
            "用我给的 query_rewrite 做性能测试",
            "用 query_rewrite 进行性能测试",
            "复核 query_rewrite 四档历史和筛选实付的先后约束",
            "换模四档回放，确认质量否决何时生效",
            "换模四档预算有没有纳入失败重试",
        ):
            with self.subTest(task=task):
                advice = skill_evolution.match(self.rules, task, "reuse")
                self.assertEqual([a["id"] for a in advice], ["switch-first"])
                self.assertEqual(advice[0]["skill"], LOOP)
                for item in ("query_rewrite.jsonl", "1、5、8、16", "357"):
                    self.assertIn(item, advice[0]["action"])
                for path in (DATASET, "docs/SWITCH_GOAL.md", "scripts/switch_loop.py", *GUIDES):
                    self.assertIn(BENCHMARK, routing.select(self.catalog, task, path), path)

    def test_other_requests_do_not_select_fixed_batch_measurement(self):
        for task in (
            "用我给定的数据集做精度测试",
            "给定数据集的精度测试",
            "指定数据集的分词检查",
            "用给定数据集只测在线并发 1、5、8、16",
            "给定的数据集做分词检查",
            "给定 query_rewrite 数据集做精度测试",
            "用 query_rewrite 做分词",
            "解释固定 Batch 1/5/8/16",
            "只跑在线并发 1、5、8、16",
            "用 query_rewrite 做精度测试",
            "用 query_rewrite 进行分词测试",
        ):
            with self.subTest(task=task):
                for path in (DATASET, "scripts/switch_loop.py", *GUIDES):
                    self.assertNotIn(BENCHMARK, routing.select(self.catalog, task, path), path)
                self.assertNotIn(
                    "switch-first",
                    [a["id"] for a in skill_evolution.match(self.rules, task, "reuse")],
                )
