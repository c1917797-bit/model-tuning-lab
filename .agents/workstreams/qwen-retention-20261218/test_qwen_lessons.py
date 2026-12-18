"""Offline replay of committed evidence. Read the original Qwen tag through the unified archive."""
import json
import re
import subprocess
import sys
import unittest
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TASK = json.loads((HERE / "task.json").read_text(encoding="utf-8"))
TAG = "refs/tags/" + TASK["retention"]["tag"]
REPORT = ROOT / ".agents/skills/ascend-benchmark-evidence/references/qwen-delivery-and-switch.md"
SWITCH = ".agents/workstreams/exp-20260910-qwen38-nvfp4-ascend-910b4/HANDOFF.md"


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=ROOT).decode()


class QwenEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = REPORT.read_text(encoding="utf-8")
        cls.tips = TASK["retention"]["parents_in_order"]
        cls.lessons, cls.delivery, cls.switch = cls.tips.values()

    def test_exact_parents_and_dependency(self):
        archived = json.loads(subprocess.check_output(
            [sys.executable, "-B", "scripts/restore_archive.py", "--resolve", TAG], cwd=ROOT))
        self.assertEqual(archived["oid"], "4b61222fcbc7a6c9ec642faa240bef21e49db912")
        commit = archived["commit"]
        self.assertEqual(git("rev-list", "--parents", "-1", commit).split()[1:], list(self.tips.values()))
        self.assertEqual(json.loads(git("show", commit + ":branches.json"))["branches"], self.tips)
        task = ".agents/workstreams/qwen35-experience-ingestion-20260909/task.json"
        dep = json.loads(git("show", self.lessons + ":" + task))["dependencies"]
        self.assertEqual([self.tips[name] for name in dep], [self.delivery])

    def test_warm_control_and_incomplete_run(self):
        data = json.loads(git("show", self.lessons + ":docs/handovers/qwen35-mtp-off/evidence.json"))
        controls = [r for r in data["records"] if r["id"].startswith("t14-")]
        self.assertEqual([r["role"] for r in controls], ["control", "control"])
        for row in controls:
            self.assertIn(f"{row['ttft_p95_ms']:.3f}", self.report)
        self.assertEqual(data["t15"]["service_exit_code"], 0)
        self.assertIs(data["t15"]["experiment_complete"], False)
        self.assertIs(data["t15"]["benchmark_json_found_in_inspected_root"], False)

    def test_distinct_latency_gates(self):
        for case in ("T32_UPSTREAM_FUSED_GDN_PREFILL", "T36_UPSTREAM_FUSED_GDN_DECODE"):
            path = "qwen35-performance-optimization/" + case + "_FINDINGS.md"
            text = git("show", self.delivery + ":" + path)
            rows = re.findall(
                r"\| (TTFT|TPOT) P95 \| ([\d.]+) ms \| ([\d.]+) ms \| [\d.]+% \| >=(\d+)%",
                text,
            )
            self.assertEqual([r[0] for r in rows], ["TTFT", "TPOT"])
            for metric, base, candidate, pct in rows:
                gap = Decimal(candidate) - Decimal(base) * (1 - Decimal(pct) / 100)
                self.assertIn(base, self.report)
                self.assertIn(candidate, self.report)
                self.assertEqual(gap <= 0, metric == "TTFT")
                if case.startswith("T36") and metric == "TPOT":
                    self.assertEqual(gap, Decimal("0.5109"))
                    self.assertIn(str(gap), self.report)

    def test_activation_did_not_qualify_backport(self):
        path = "qwen35-performance-optimization/T37_PA_WORKSPACE_REUSE_FINDINGS.md"
        text = git("show", self.delivery + ":" + path)
        self.assertIn("all four ranks emitted", text)
        lengths = re.findall(r"produced (\d+) completion tokens", text)
        self.assertEqual(lengths, ["104", "113"])
        self.assertIn("900-second outer timeout", text)
        self.assertIn("behavioral rejection", text)

    def test_single_arm_two_filters(self):
        text = git("show", self.switch + ":" + SWITCH)
        scores = re.findall(r"(?:Strict|flexible)(\d+)/(\d+)=", text)
        self.assertEqual(len(scores), 2)
        self.assertEqual({n for _, n in scores}, {"1319"})
        for hits, n in scores:
            self.assertIn(f"{hits}/{n}", self.report)
            self.assertIn(f"{100 * int(hits) / int(n):.2f}%", self.report)
        self.assertIn("full single-arm GSM8K result", text)

    def test_switch_remains_incomplete(self):
        text = git("show", self.switch + ":" + SWITCH)
        self.assertIn("252rows changed,530empty assistant turns removed", text)
        self.assertIn("26841 entries", text)
        first_update = " ".join(text.split("## PRIORITY OVERRIDE", 1)[0].split())
        self.assertIn("normalized PERFORMANCE r1", first_update)
        self.assertIn("no performance result yet", first_update)
        self.assertIn("终态未核实", self.report)

    def test_pinned_sources(self):
        links = re.findall(r"/blob/([0-9a-f]{40})/([^)\s]+)", self.report)
        self.assertEqual({oid for oid, _ in links}, set(self.tips.values()))
        for oid, path in links:
            git("cat-file", "-e", oid + ":" + path)


if __name__ == "__main__":
    unittest.main()
