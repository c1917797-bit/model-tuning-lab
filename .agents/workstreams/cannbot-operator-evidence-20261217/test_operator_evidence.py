"""CPU-only controls for the operator skill and its standalone CLI."""

import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

AGENTS = Path(__file__).resolve().parents[2]
SKILL = AGENTS / "skills/ascend-operator-optimization"
CLI = SKILL / "scripts/audit_confirmation.py"
EXPERIMENT = AGENTS / "experiments/exp-20261217-mrope-double-buffer.yaml"


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


class Comparison(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "reports").mkdir()
        (self.root / "optimization").mkdir()
        self.campaign = self.root / "campaign.json"
        self.state = self.root / "optimization/state.json"
        write(self.campaign, {"operator": "Synthetic", "cases": [
            {"case_id": key, "baseline_us": 20, "target_us": 10}
            for key in ("tail", "main")]})
        self.result = {"status": "accepted", "minimum_gain": .05, "conservative_gain": 25,
                       "scores": {"parent": [75, 75], "candidate": [100, 100]}}
        self.trial = {
            "parent": "1" * 32, "candidate": "2" * 32, "improved": True,
            "confirmation": {"parent_start": 3, "candidate_start": 1, "required_reports": 2},
            "acceptance": self.result,
        }
        self.data = {
            "inputs": {"campaign_sha256": hashlib.sha256(self.campaign.read_bytes()).hexdigest(),
                       "config": {"min_score_improvement": .05, "improvement_repeats": 1}},
            "cycles": [{}, self.trial],
        }
        for snapshot, n, elapsed in (("1", 3, 20), ("1", 4, 20), ("2", 1, 10), ("2", 2, 10)):
            self.sample = self.root / "reports" / f"{snapshot * 32}-{n}.json"
            self.report = {"operator": "Synthetic", "cases": [
                {"case_id": key, "passed": True, "elapsed_us": elapsed}
                for key in ("main", "tail")]}
            write(self.sample, self.report)

    def invoke(self, code, cycle=2):
        write(self.state, self.data)
        p = subprocess.run([sys.executable, "-B", str(CLI), "--campaign", str(self.campaign),
                            "--root", str(self.root), "--cycle", str(cycle)],
                           text=True, capture_output=True)
        self.assertEqual(p.returncode, code, (p.stdout, p.stderr))
        if code == 2:
            self.assertIn("cannot audit evidence", p.stderr)
            return
        return json.loads(p.stdout)

    def test_confirmed_score_does_not_claim_model_impact(self):
        out = self.invoke(0)
        self.assertTrue(out["score_rule_passed"])
        self.assertIn("model impact", out["unchecked"])
        self.assertEqual(out["candidate_at_target_every_repeat"], ["tail", "main"])
        self.assertEqual(out["cases_us"]["tail"]["parent"], ["20", "20"])

    def test_high_first_score_with_marginal_repeat(self):
        # The second score exactly equals the threshold above the best parent.
        for row in self.report["cases"]:
            row["elapsed_us"] = 500 / 25.05
        write(self.sample, self.report)
        self.result.update(status="unconfirmed_improvement", conservative_gain=.05)
        self.result["scores"]["candidate"][1] = 75.05
        self.trial["improved"] = False
        out = self.invoke(1)
        self.assertFalse(out["score_rule_passed"])
        self.assertEqual(out["candidate_at_target_every_repeat"], [])
        self.result["status"] = "accepted"
        self.invoke(2)

    def test_bad_rows(self):
        a, b = self.report["cases"]
        for rows in ([a], [a, a], [a, b, dict(a, case_id="extra")],
                     [a, dict(b, passed=False)], [a, dict(b, passed=1)],
                     *([a, dict(b, elapsed_us=v)] for v in (0, -1, True, float("nan"), 11))):
            with self.subTest(rows=rows):
                write(self.sample, dict(self.report, cases=rows))
                self.invoke(2)

    def test_wrong_operator_or_missing_file(self):
        write(self.sample, dict(self.report, operator="Other"))
        self.invoke(2)
        self.sample.unlink()
        self.invoke(2)

    def test_wrong_score_gain_or_pin(self):
        for key, value in (("minimum_gain", .01), ("conservative_gain", 26),
                           ("scores", {"parent": [75], "candidate": [100, 100]})):
            with self.subTest(key=key):
                original = self.result[key]
                self.result[key] = value
                self.invoke(2)
                self.result[key] = original
        self.invoke(2, cycle=0)
        self.campaign.write_bytes(self.campaign.read_bytes() + b" ")
        self.invoke(2)

class Lessons(unittest.TestCase):
    def test_scoped_rejection(self):
        record = EXPERIMENT.read_text(encoding="utf-8")
        parent, candidate = [json.loads(v, parse_float=Decimal)
                             for v in re.findall(r"^    scores: (.*)$", record, re.M)]
        gain = min(candidate) - max(parent)
        self.assertGreater(max(candidate), max(parent))
        self.assertLess(gain, 0)
        recorded = Decimal(re.search(r"conservative_gain: (.*)", record)[1])
        self.assertLess(abs(gain - recorded), Decimal("1e-12"))
        self.assertIn("decision: rejected", record)

    def test_bf16_witness(self):
        reference = (15 / 32) * .875 / math.sqrt(20.44921875 / 256 + 1e-6)
        step = 2 ** (math.floor(math.log2(reference)) - 7)
        nearest = round(reference / step) * step
        self.assertEqual(nearest, 1.453125)
        self.assertGreater(abs(nearest - reference), .001)
        self.assertLess(abs(nearest - reference), .01)

    def test_tiling_needs_both_coverage_and_no_duplicates(self):
        def covers(tiles, stride):
            indices = [core * stride + tile for core in range(32) for tile in range(tiles)]
            return sorted(indices) == list(range(256))
        self.assertFalse(covers(4, 4))
        self.assertFalse(covers(8, 4))
        self.assertTrue(covers(8, 8))

    def test_routes_and_relative_links(self):
        registry = (AGENTS / "skills.registry.yaml").read_text(encoding="utf-8")
        self.assertEqual(registry.count("  - id: " + SKILL.name + "\n"), 1)
        for owner in ("paper-to-ascend", "paper-to-ascend-reproduction",
                      "ascend-cannbot-profiler", "ascend-performance-optimization",
                      "ascend-benchmark-evidence"):
            path = AGENTS / "skills" / owner / "SKILL.md"
            self.assertIn("../" + SKILL.name + "/SKILL.md", path.read_text(encoding="utf-8"))
        for path in SKILL.rglob("*.md"):
            for link in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
                if not link.startswith("https://"):
                    self.assertTrue((path.parent / link).is_file(), link)


if __name__ == "__main__":
    unittest.main()
