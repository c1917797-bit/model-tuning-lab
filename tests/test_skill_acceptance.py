"""Bounded offline acceptance. Never connect to the target or run archived code."""
import hashlib
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import check_skill_acceptance as checks
finally:
    sys.path.pop(0)


def skill(name):
    return (ROOT / ".agents/skills" / name / "SKILL.md").read_text(encoding="utf-8")


class AcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entries = checks.catalog()
        cls.cases = checks.read_yaml(checks.CASES)["cases"]

    def test_registered_decisions_and_flipped_inputs(self):
        rows = checks.audit(self.entries)
        self.assertEqual(len(rows), len(self.entries))
        self.assertEqual(sum(r["evidence_links"] for r in rows), 390)
        self.assertEqual(sum(r["historical_status"] == "verified" for r in rows), 13)
        self.assertEqual(sum(r["historical_status"] == "partial-evidence" for r in rows), 16)

    def test_request_cannot_escape_scope_or_survive_missing_trigger(self):
        for name, case in self.cases.items():
            with self.subTest(name=name):
                self.assertEqual(checks.select(self.entries, case["request"], "unrelated/file.txt"), [])
                without = dict(self.entries)
                without[name] = dict(without[name], triggers=[])
                self.assertNotIn(name, checks.select(without, case["request"], case["path"]))

    def test_neighbors_own_distinct_actions(self):
        examples = [
            ("examples/aclnn-quickstart/README.md", "kernel faster but ACLNN caller still waits",
             "ascend-operator-optimization"),
            ("docs/plan.md", "Paper-to-Ascend", "paper-to-ascend"),
            ("docs/plan.md", "PAPER-to-Ascend   report", "paper-to-ascend-reporting"),
            ("docs/plan.md", "论文复现实验", "paper-to-ascend-reproduction"),
            ("scripts/test.py", "最小可验证实现", "ascend-canary-implementation"),
            ("scripts/test.py", "新技术 monkeypatch 交付", "runtime-monkeypatch-delivery"),
            ("scripts/test.py", "质量回归测试", "ascend-model-quality-evaluation"),
            ("scripts/test.py", "复核模型切换、长矩阵干扰和中断的精度测试", "ascend-benchmark-evidence"),
            ("scripts/test.py", "采集昇腾算子性能数据", "ascend-cannbot-profiler"),
            ("scripts/test.py", "根据瓶颈实施优化", "ascend-performance-optimization"),
            ("scripts/test.py", "验收性能收益", "ascend-benchmark-evidence"),
        ]
        for path, query, expected in examples:
            with self.subTest(query=query):
                self.assertEqual(checks.select(self.entries, query, path), [expected])

    def test_ambiguity_and_unknown_are_explicit(self):
        self.assertEqual(checks.select(self.entries, "精度测试和验收性能收益", "scripts/test.py"),
                         ["ascend-benchmark-evidence", "ascend-model-quality-evaluation"])
        self.assertEqual(checks.select(self.entries, "Paper-to-Ascendancy", "docs/new.md"), [])
        self.assertEqual(checks.select(self.entries, "Paper-to-Ascend report", "CLAUDE.md"), [])
        # An out-of-scope specific action cannot silently fall back to its generic parent.
        self.assertEqual(checks.select(self.entries, "Paper-to-Ascend report", "scripts/test.py"), [])

    def test_path_components(self):
        for path in ["../AGENTS.md", "docs/../README.md", "/docs/x", "C:\\docs\\a"]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                checks.select(self.entries, "Paper-to-Ascend", path)
        self.assertFalse(checks.matches(["docs", "a", "b"], ["docs", "*"]))
        self.assertTrue(checks.matches(["docs", "a", "b"], ["docs", "**", "b"]))
        self.assertTrue(checks.matches(["docs", "b"], ["docs", "**", "b"]))

    def test_normalized_duplicate_triggers_are_rejected(self):
        doc = checks.read_yaml(checks.REGISTRY)
        doc["skills"][0]["triggers"].append(" PAPER-to-Ascend    REPORT ")
        with patch.object(checks, "read_yaml", return_value=doc), self.assertRaisesRegex(ValueError, "duplicate trigger"):
            checks.catalog()

    def test_missing_case_is_a_failure(self):
        cases = dict(self.cases)
        cases.pop(checks.OPERATOR)
        with self.assertRaisesRegex(ValueError, "cases do not match registry"):
            checks.replay(self.entries, cases, {})

    def test_altered_archive_cannot_support_a_decision(self):
        case = dict(skill="sample", tested_main_commit="base", tested_registry_git_blob_oid="index",
                    tested_skill_git_blob_oid="skill", evidence=[
                        dict(path="file", sha256=hashlib.sha256(b"original").hexdigest())])
        blobs = {
            "base:" + checks.REGISTRY: ("index", b""),
            "base:.agents/skills/sample/SKILL.md": ("skill", b""),
            checks.HISTORY + ":file": ("file", b"original"),
        }
        checks.verify_case("sample", case, blobs)
        for key in blobs:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "mismatch"):
                checks.verify_case("sample", case, dict(blobs, **{key: ("different", b"changed")}))

    def test_incomplete_worker_evidence_never_passes_all_hot(self):
        gate = checks.GATES["runtime-monkeypatch-delivery"]
        for scored, hot, expected in ((0, 0, False), (57, 52, False), (57, 58, False), (57, 57, True)):
            self.assertIs(gate(dict(r12_scored_responses=scored, r12_four_worker_hot_proofs=hot)), expected)

    def test_current_contract_boundaries(self):
        quality = skill("ascend-model-quality-evaluation")
        settings = re.findall(r"enable_thinking=(true|false)" + r".*?max_output_tokens=(\d+)", quality)
        self.assertCountEqual(settings, [("false", "1024"), ("true", "2048")])
        self.assertIn("ignore_eos=false", quality)
        for name in ("ascend-model-quality-evaluation", "ascend-npu-environment-orientation", "paper-to-ascend"):
            self.assertIn("../ascend-benchmark-evidence/SKILL.md#baseline-reuse", skill(name))
        self.assertIn("## Baseline reuse", skill("ascend-benchmark-evidence"))
        self.assertNotIn("currently forbids", skill("paper-to-ascend"))
        self.assertNotIn("exceeds 120 lines", skill("mst-skill-tree-design"))

    def test_live_repository_entrypoints(self):
        self.assertEqual((ROOT / "CLAUDE.md").read_text(encoding="utf-8").strip(), "@AGENTS.md")
        handoff = (ROOT / ".agents/HANDOFF.md").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"^## (\d+)\.", handoff, re.M), [str(i) for i in range(9)])
        policy = checks.read_yaml(".agents/git-policy.yaml")["workstream_routing"]["lifecycle"]
        self.assertGreater(policy["default_active_worktree_budget"], 0)
        for name in ("mst-parallel-workstreams", "chicaihong01-host-maintenance"):
            self.assertIn(".agents/git-policy.yaml", skill(name))
            self.assertNotRegex(skill(name), r"worktree budget (?:of|is) \w+")
        self.assertIn("task.json", skill("mst-repo-onboarding"))
        self.assertIn("../mst-skill-tree-design/SKILL.md#default-first-tree", skill("mst-repo-transformation"))


if __name__ == "__main__":
    unittest.main()
