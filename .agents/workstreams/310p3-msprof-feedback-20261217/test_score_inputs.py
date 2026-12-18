"""Offline checks for a standalone run before an accepted parent exists."""

import json
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path


SCRIPT = (Path(__file__).resolve().parents[2] /
          "skills/ascend-operator-optimization/scripts/check_score_inputs.py")


class ScoreInputTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.campaign = Path(temp.name) / "campaign.json"
        self.report = Path(temp.name) / "baseline.json"
        self.cases = [
            {"case_id": "control", "baseline_us": 100, "target_us": 35},
            {"case_id": "fp32-65536", "baseline_us": 84.840, "target_us": 58.540},
        ]
        self.samples = [
            {"case_id": "fp32-65536", "passed": True, "elapsed_us": 55.297},
            {"case_id": "control", "passed": True, "elapsed_us": 1},
        ]

    def run_check(self, expected, report=True, revision="ba2de6e"):
        cmd = [sys.executable, "-B", str(SCRIPT), "--campaign", str(self.campaign)]
        if revision:
            cmd.extend(["--scoring-revision", revision])
        if report:
            cmd.extend(["--report", str(self.report)])
        before = {}
        for path, rows in [(self.campaign, self.cases), (self.report, self.samples)]:
            before[path] = json.dumps({"operator": "AddExample", "cases": rows}).encode()
            path.write_bytes(before[path])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(proc.returncode, expected, (proc.stdout, proc.stderr))
        for path, raw in before.items():
            self.assertEqual(path.read_bytes(), raw)
        return json.loads(proc.stdout) if proc.stdout else proc.stderr

    def test_static_check_distinguishes_invalid_and_conditional(self):
        result = self.run_check(1, report=False)
        self.assertEqual(result["needs_measurement"], ["fp32-65536"])
        row = result["cases"]["fp32-65536"]
        self.assertEqual(Decimal(row["elapsed_us_must_exceed"]), Decimal("57.692"))
        legacy = self.run_check(1, report=False, revision="3ed2864")
        self.assertEqual(Decimal(legacy["cases"]["fp32-65536"]["elapsed_us_must_exceed"]),
                         Decimal("32.24"))
        self.assertEqual(self.run_check(0, revision="3ed2864")["invalid_cases"], [])
        self.cases[1]["target_us"] = 72.114  # 85% of the raw baseline
        self.assertEqual(self.run_check(2, report=False)["cases"]["fp32-65536"]["status"],
                         "target_must_be_below_anchor")

    def test_first_report_would_catch_all_ten_retries(self):
        # One measured failing case from each original baseline report.
        for elapsed in (55.297, 53.841, 52.953, 47.240, 54.430,
                        53.854, 55.320, 52.585, 50.803, 50.896):
            with self.subTest(elapsed=elapsed):
                self.samples[0]["elapsed_us"] = elapsed
                result = self.run_check(2)
                self.assertEqual(result["invalid_cases"], ["fp32-65536"])
                self.assertEqual(Decimal(result["cases"]["fp32-65536"]["denominator_us"]),
                                 Decimal(str(elapsed)) - Decimal("57.692"))
                self.assertEqual(result["cases"]["fp32-65536"]["status"],
                                 "nonpositive_denominator")
        self.cases[1]["target_us"] = 29.694
        self.assertEqual(self.run_check(0, report=False)["needs_measurement"], [])
        self.assertEqual(self.run_check(0)["invalid_cases"], [])

    def test_strict_boundary_and_case_order(self):
        self.samples[0]["elapsed_us"] = 57.692
        self.assertEqual(self.run_check(2)["invalid_cases"], ["fp32-65536"])
        self.samples[0]["elapsed_us"] = 57.693
        self.assertEqual(self.run_check(0)["cases"]["fp32-65536"]["status"], "valid_for_sample")

    def test_require_revision_and_complete_correct_measurements(self):
        self.assertIn("--scoring-revision", self.run_check(2, revision=None))
        self.samples[1]["passed"] = False
        self.assertIn("evaluator failed control", self.run_check(2))
        self.samples.pop()
        self.assertIn("incomplete or extra cases", self.run_check(2))


if __name__ == "__main__":
    unittest.main()
