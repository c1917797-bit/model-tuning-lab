"""Exercise the owner's original workload without an inference engine."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest

from switch_rewrite_capture_cases import cpu_activate
from switch_rewrite_metrics_cases import receipt_for, sample_plan

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import check_skill_acceptance as routing
    import switch_joint
    import switch_query_rewrite as flow
    from switch_trial import digest
finally:
    sys.path.pop(0)


class QueryRewrite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = flow.plan(sample_plan("cpu_diagnostic")["arms"], scope="cpu_diagnostic")

    def test_exact_input_and_fixed_batches(self):
        info = flow.inspect()
        self.assertEqual(
            info["dataset_sha256"],
            "a7a1c93be3a64843d2a4e316f39fbe1bd2c9d4bc7b8bb28776d121e0154b056e",
        )
        self.assertEqual(
            info["workload_sha256"],
            "9d306bff5f2273b8cfe6ef176a93251fe71b9d3f58a1bb7f35fa18c6c356da01",
        )
        self.assertEqual((info["rows"], info["distinct"], info["answer_labels"]), (357, 335, 0))
        self.assertFalse(info["timing_measured"])
        self.assertEqual([x["batch"] for x in info["fixed_batch_matrix"]], [1, 5, 8, 16])
        for row in info["fixed_batch_matrix"]:
            self.assertEqual((row["required_main"], row["required_tail"]), (320, 37))
            for name in ("new_native", "old_best"):
                self.assertEqual(row[name], dict(status="unmeasured"))
        keys = [digest([flow.SHA256, i + 1]) for i in range(357)]
        corpus = flow.corpus()
        self.assertEqual(list(corpus), keys)
        self.assertTrue(all(x.endswith("<|im_start|>assistant") for x in corpus.values()))
        self.assertFalse(
            any(
                self.plan[k]
                for k in (
                    "add_special_tokens",
                    "apply_chat_template",
                    "ignore_eos",
                    "prefix_cache",
                    "quality_reference",
                )
            )
        )
        for i, (width, count, tail, pad) in enumerate(
            ((1, 320, 37, 0), (5, 64, 8, 3), (8, 40, 5, 3), (16, 20, 3, 11))
        ):
            a, b = self.plan["batches"][i], self.plan["coverage"][i]
            self.assertEqual(
                (a["batch"], b["batch"], len(a["groups"]), len(b["groups"]), b["padding"]),
                (width, width, count, tail, pad),
            )
            self.assertTrue(all(len(g) == width for g in a["groups"] + b["groups"]))
            self.assertEqual(sum(a["groups"] + b["groups"], []), keys + keys[:pad])

    def test_second_pair_flags_only_comparable_regressions_per_width(self):
        # The real four-width request schedule, synthetic outputs and clocks only.
        for same in (False, True):
            with self.subTest(same_tokenizer=same):
                arms = sample_plan()["arms"]
                if same:
                    arms["old_best"]["tokenizer_sha256"] = arms["new_native"]["tokenizer_sha256"]
                p = flow.plan(arms, scope="fixture")
                front = receipt_for(p)
                earlier = receipt_for(p, section="coverage")
                main = receipt_for(p, control="old_best", prior=front)
                tail = receipt_for(p, control="old_best", prior=front, section="coverage")
                # Old generation wins at Batch 16. Make the tail fast too, but keep
                # all supplemental measurements out of the primary ratios.
                for part in (main, tail):
                    for pair in part["batches"][-1]["rounds"]:
                        old = next(a for a in pair if a["name"] == "old_best")
                        for group in old["groups"]:
                            start = group["start_ns"]
                            for row in group["requests"]:
                                for field in ("first_ns", "last_ns", "end_ns"):
                                    row[field] = start + (row[field] - start) // 4
                flow.check(p)
                primary = flow.metrics.verify(p, main, prior=front)
                extra = flow.metrics.verify_coverage(
                    p, main, tail, prior=front, prior_coverage=earlier
                )
                self.assertTrue(extra["full_chain"] and extra["combined_output_consistent"])
                self.assertEqual(extra["covered_requests"], 357)
                self.assertFalse(primary["front_gate"] or primary["service_evidence"])
                self.assertTrue(all(not b["reasons"] for b in primary["batches"][:-1]))
                self.assertTrue(all(not b["reasons"] for b in extra["batches"]))
                last = primary["batches"][-1]
                ratios = last["candidate_over_control"]
                self.assertEqual(ratios["requests_per_s"], 0.5)
                self.assertEqual(ratios["ttft_p95_ms"], 2)
                self.assertEqual(ratios["tokens_per_s"], 0.5 if same else None)
                self.assertEqual(ratios["tpot_p95_ms"], 2 if same else None)
                expected = {"requests_per_s", "ttft_p95_ms", "e2e_p95_ms"}
                if same:
                    expected.update(("tokens_per_s", "tpot_p95_ms"))
                self.assertEqual(set(last["reasons"]), {"regression." + k for k in expected})

    def test_missing_edited_or_lf_copy_cannot_replace_input(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / flow.DATA.name
            with self.assertRaises(FileNotFoundError):
                flow.inspect(p)
            raw = flow.DATA.read_bytes()
            for data in (raw[:-3], raw.replace(b"\r\n", b"\n"), b" " + raw[1:]):
                p.write_bytes(data)
                with self.assertRaisesRegex(ValueError, "SHA256"):
                    flow.check(self.plan, p)

    def test_each_fixed_width_is_mandatory_in_both_sections(self):
        flow.check(self.plan)
        for section in ("batches", "coverage"):
            for index, width in enumerate((1, 5, 8, 16)):
                with self.subTest(section=section, batch=width):
                    incomplete = deepcopy(self.plan)
                    self.assertEqual(incomplete[section].pop(index)["batch"], width)
                    with self.assertRaisesRegex(ValueError, "protocol drift"):
                        flow.check(incomplete)

    def test_tail_cannot_replace_the_last_original_with_a_duplicate(self):
        # All group counts, widths and padding still match. Only row 357 changes.
        for index, width in enumerate((1, 5, 8, 16)):
            with self.subTest(batch=width):
                p = deepcopy(self.plan)
                groups = p["coverage"][index]["groups"]
                batch, offset = divmod(flow.ROWS - flow.COMMON - 1, width)
                self.assertEqual(groups[batch][offset], digest([flow.SHA256, flow.ROWS]))
                groups[batch][offset] = groups[0][0]
                with self.assertRaisesRegex(ValueError, "protocol drift"):
                    flow.check(p)

    def test_plan_cannot_silently_change_workload(self):
        for k, v in (
            ("coverage", []),
            ("apply_chat_template", True),
            ("prefix_cache", True),
            ("ignore_eos", True),
            ("add_special_tokens", True),
            ("repeats", 2),
        ):
            with self.subTest(key=k), self.assertRaises(ValueError):
                flow.check(dict(self.plan, **{k: v}))
        p = deepcopy(self.plan)
        p["batches"][0]["groups"].reverse()
        with self.assertRaises(ValueError):
            flow.check(p)

    def test_offline_roundtrip_requires_both_receipts_and_denies_cpu_gate(self):
        main = flow.collect(self.plan, cpu_activate)
        tail = flow.collect(self.plan, cpu_activate, section="coverage", main=main)
        out = flow.report(self.plan, main, tail)
        self.assertEqual((out["rows_per_width"], out["fixed_batches"]), (357, [1, 5, 8, 16]))
        self.assertTrue(out["valid_outputs"] and out["coverage"]["paired_coverage"])
        for row in out["fixed_batch_matrix"]:
            self.assertEqual(row["new_native"], dict(status="unmeasured", reason="diagnostic_only"))
            self.assertEqual(row["old_best"], dict(status="unmeasured"))
        for k in (
            "ready_for_old_best",
            "service_evidence",
            "quality_evidence",
            "deployment_permitted",
        ):
            self.assertFalse(out[k])
        self.assertFalse("<|im_start|>" in json.dumps([self.plan, main, tail, out]))
        for prev in (None, tail):
            with self.assertRaises(ValueError):
                flow.collect(self.plan, None, prior=main, prior_coverage=prev)
        with self.assertRaises(ValueError):
            flow.report(self.plan, main, main)
        tail["batches"].pop()
        with self.assertRaises(ValueError):
            flow.report(self.plan, main, tail)

    def test_tail_never_activates_without_the_current_paired_primary(self):
        def unexpected(*args):
            self.fail("attempted to activate before validating the 320-row primary")

        for invalid in (None, {}, {"section": "coverage"}):
            with self.subTest(main=invalid), self.assertRaises(ValueError):
                flow.collect(self.plan, unexpected, section="coverage", main=invalid)

    def test_maintainer_finds_pinned_benchmark_without_a_filename(self):
        catalog = routing.catalog()
        skill = "ascend-benchmark-evidence"
        for task in (
            "用我给定的数据集进行性能测试",
            "换模后按指定数据集测性能",
            "请用指定数据集进行性能测试",
            "用我指定的数据跑换模性能",
            "换模后用我的数据测 1、5、8、16",
            "用我给定的数据集进行性能测试这个要求也沉淀到我的维护者skill的代码仓中",
            "用我的数据测性能",
            "请用指定数据集跑性能",
            "固定 Batch 1、5、8、16 的性能测试",
        ):
            for path in (
                "scripts/switch_loop.py",
                "benchmarks/query_rewrite/README.md",
                ".agents/skills/ascend-benchmark-evidence/references/qwen-delivery-and-switch.md",
                "docs/SWITCH_REWRITE_SEPARATION.md",
            ):
                with self.subTest(task=task, path=path):
                    self.assertIn(skill, routing.select(catalog, task, path))
        for task in ("用我给定的数据集进行精度测试", "读入指定数据集", "解释 Batch 1、5、8、16"):
            self.assertNotIn(skill, routing.select(catalog, task, "scripts/switch_loop.py"))

    def test_switch_entrypoints_select_the_benchmark_and_replay_the_warning(self):
        catalog = routing.catalog()
        skill = "ascend-benchmark-evidence"
        paths = (
            "README.md",
            "AGENTS.md",
            ".agents/HANDOFF.md",
            ".agents/skills/ascend-inference-tuning-loop/references/switch-p0.md",
            "docs/SWITCH_LOOP.md",
            "docs/SWITCH_P0.md",
            "docs/SWITCH_JOINT.md",
            "docs/SWITCH_GOAL.md",
            "benchmarks/query_rewrite/README.md",
            "scripts/switch_loop.py",
            "configs/switch_engine.json",
        )
        for task in (
            "用我给定的数据集进行性能测试这个要求也沉淀到我的维护者skill的代码仓中",
            "用我指定的数据集做性能测试",
            "请用指定数据集做性能测试",
            "用我给的数据集测性能",
            "换模后做性能测试",
            "模型切换后跑固定 Batch 1/5/8/16",
        ):
            _, warnings = switch_joint.switch_loop.route(dict(mode="joint", task=task))
            self.assertIn("switch-first", warnings)
            for path in paths:
                with self.subTest(task=task, path=path):
                    self.assertIn(skill, routing.select(catalog, task, path))
        for task in ("按我的数据集做精度测试", "解释固定 Batch 1/5/8/16", "用我给的数据集做分词"):
            for path in paths:
                with self.subTest(task=task, path=path):
                    self.assertNotIn(skill, routing.select(catalog, task, path))

    def test_quickstart_uses_the_pinned_widths_and_counts(self):
        info = flow.inspect()
        widths = [str(row["batch"]) for row in info["fixed_batch_matrix"]]
        for path, separator in (
            ("README.md", "、"),
            ("docs/SWITCH_LOOP.md", "、"),
            (".agents/HANDOFF.md", ", "),
        ):
            text = (ROOT / path).read_text(encoding="utf-8")
            for item in (flow.DATA.name, separator.join(widths), "joint rewrite inspect"):
                self.assertIn(item, text, path)
            for count in ("main_requests", "coverage_requests", "all_requests"):
                self.assertIn(str(info["batches"][0][count]), text, path)

    def test_tuning_skill_and_switch_warning_follow_the_actual_matrix(self):
        skill = "ascend-inference-tuning-loop"
        loop = switch_joint.switch_loop
        info = flow.inspect()
        widths = ", ".join(str(item["batch"]) for item in info["fixed_batch_matrix"])
        text = (ROOT / ".agents" / "skills" / skill / "SKILL.md").read_text(encoding="utf-8")
        for expected in (
            flow.DATA.name,
            "fixed batch **" + widths + "**",
            "joint rewrite inspect",
            "joint rewrite report",
            str(info["rows"]),
        ):
            self.assertIn(expected, text)
        for task in (
            "用我给定的数据集进行性能测试",
            "请用 query_rewrite.jsonl 测四档",
            "换模性能测试",
            "用我指定的数据跑换模性能",
            "换模后用我的数据测 1、5、8、16",
            "请用指定数据集进行性能测试",
            "用我的数据测性能",
            "请用指定数据集跑性能",
            "换模后按指定数据集测性能",
            "固定 Batch 1、5、8、16 的性能测试",
            "换模后固定批量性能验证",
            "query_rewrite 固定批量性能验证",
        ):
            skills, warnings = loop.route(dict(mode="joint", task=task))
            self.assertIn(skill, skills)
            self.assertIn("ascend-benchmark-evidence", skills)
            self.assertIn("switch-first", warnings)
        _, warnings = loop.route(dict(mode="joint", task="用我给定的数据集进行精度测试"))
        self.assertNotIn("switch-first", warnings)

    def test_copyable_goal_includes_the_required_workload(self):
        # A maintainer can resume from the /goal block alone, without the preamble.
        text = (ROOT / "docs/SWITCH_GOAL.md").read_text(encoding="utf-8")
        goal = text.split("~~~text\n/goal ", 1)[1].split("\n~~~", 1)[0]
        info = flow.inspect()
        widths = "、".join(str(b["batch"]) for b in info["batches"])
        self.assertIn(flow.DATA.relative_to(ROOT).as_posix(), goal)
        self.assertIn("固定 Batch " + widths, goal)
        self.assertIn("并发 " + widths, goal)
        for rows in ("main_requests", "coverage_requests", "all_requests"):
            self.assertIn(str(info["batches"][0][rows]), goal)
        self.assertIn("joint rewrite report", goal)

    def test_routing_and_cli(self):
        for task in (
            "换模后固定批量性能验证",
            "query_rewrite 固定批量性能验证",
            "模型切换后的性能验证",
            "换模性能测试",
            "模型切换后的性能测试",
            "请用 query_rewrite.jsonl 测四档",
        ):
            self.assertIn(
                "ascend-benchmark-evidence",
                routing.select(routing.catalog(), task, "scripts/switch_loop.py"),
            )
        stream = StringIO()
        with redirect_stdout(stream):
            switch_joint.main(["rewrite", "inspect"])
        self.assertEqual(json.loads(stream.getvalue()), flow.inspect())
        with tempfile.TemporaryDirectory() as folder:
            arms = Path(folder) / "arms.json"
            target = Path(folder) / "plan.json"
            arms.write_text(json.dumps(self.plan["arms"]), encoding="utf-8")
            cmd = ["rewrite", "plan", "--arms", str(arms), "--out", str(target)]
            with redirect_stdout(StringIO()):
                switch_joint.main(cmd)
                with self.assertRaises(FileExistsError):
                    switch_joint.main(cmd)
            flow.check(json.loads(target.read_bytes()))
