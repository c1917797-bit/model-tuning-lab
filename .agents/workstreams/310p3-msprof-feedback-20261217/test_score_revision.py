"""Synthetic CPU controls for the two standalone CannBot scoring revisions."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path


CLI = Path(__file__).resolve().parents[2] / "skills/ascend-operator-optimization/scripts/audit_confirmation.py"


class ScoreRevision(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "reports").mkdir()
        (self.root / "optimization").mkdir()
        self.campaign = self.root / "campaign.json"
        self.result = {"status": "accepted", "minimum_gain": .05, "conservative_gain": 15,
                       "scores": {"parent": [70, 75], "candidate": [100, 90]}}
        self.trial = {
            "parent": "1" * 32, "candidate": "2" * 32, "improved": True,
            "confirmation": {"parent_start": 3, "candidate_start": 1, "required_reports": 2},
            "acceptance": self.result,
        }
        self.inputs = {"config": {"min_score_improvement": .05, "improvement_repeats": 1}}
        self.pin(20)
        # B=14, T=10. Scores for this single case are 50 + 200 / (elapsed_us - 6).
        for side, n, elapsed in (("parent", 3, 16), ("parent", 4, 14),
                                 ("candidate", 1, 10), ("candidate", 2, 11)):
            self.sample = self.root / "reports" / f"{self.trial[side]}-{n}.json"
            self.write_sample(elapsed)

    def pin(self, baseline):
        case = {"case_id": "main", "baseline_us": baseline, "target_us": 10}
        self.campaign.write_text(json.dumps({"operator": "Synthetic", "cases": [case]}), encoding="utf-8")
        self.inputs["campaign_sha256"] = hashlib.sha256(self.campaign.read_bytes()).hexdigest()

    def write_sample(self, elapsed):
        case = {"case_id": "main", "elapsed_us": elapsed, "passed": True}
        self.sample.write_text(json.dumps({"operator": "Synthetic", "cases": [case]}), encoding="utf-8")

    def invoke(self, expected, revision="ba2de6e"):
        state = self.root / "optimization/state.json"
        state.write_text(json.dumps({"inputs": self.inputs, "cycles": [self.trial]}), encoding="utf-8")
        args = [sys.executable, "-B", str(CLI), "--campaign", str(self.campaign),
                "--root", str(self.root), "--cycle", "1"]
        if revision is not None:
            args.extend(["--scoring-revision", revision])
        proc = subprocess.run(args, text=True, capture_output=True)
        self.assertEqual(proc.returncode, expected, (proc.stdout, proc.stderr))
        return proc.stderr if expected == 2 else json.loads(proc.stdout)

    def test_explicit_revision_and_legacy_default(self):
        summary = self.invoke(0)
        self.assertEqual(summary["scoring_revision"], "ba2de6e")
        self.assertEqual(Decimal(summary["cases_us"]["main"]["anchor"]), 14)
        self.assertEqual(Decimal(summary["margin_points"]), 15)
        self.assertIn("score differs", self.invoke(2, None))
        self.assertIn("score differs", self.invoke(2, "3ed2864"))
        self.assertIn("invalid choice", self.invoke(2, "auto"))
        self.pin(14)
        self.assertEqual(self.invoke(0, None), self.invoke(0, "3ed2864"))
        self.assertIn("invalid positive anchors", self.invoke(2))

    def test_margin_exactly_at_threshold_is_unconfirmed(self):
        self.write_sample(6 + 200 / 25.05)
        self.result["scores"]["candidate"][1] = 75.05
        self.result.update(status="unconfirmed_improvement", conservative_gain=.05)
        self.trial["improved"] = False
        self.assertFalse(self.invoke(1)["score_rule_passed"])

    def test_invalid_denominators_and_missing_report(self):
        for elapsed in (6, 5):
            with self.subTest(elapsed=elapsed):
                self.write_sample(elapsed)
                self.assertIn("bad score denominator", self.invoke(2))
        self.sample.unlink()
        self.assertIn("cannot audit evidence", self.invoke(2))

    def test_repeats_and_campaign_digest_still_checked(self):
        self.inputs["config"]["improvement_repeats"] = 2
        self.assertIn("repeat count mismatch", self.invoke(2))
        self.inputs["config"]["improvement_repeats"] = 1
        self.campaign.write_bytes(self.campaign.read_bytes() + b" ")
        self.assertIn("campaign digest differs", self.invoke(2))


if __name__ == "__main__":
    unittest.main()
