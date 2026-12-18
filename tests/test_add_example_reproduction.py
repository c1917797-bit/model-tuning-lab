"""CPU-only checks of the public AddExample package. Never install an operator."""
import importlib.util
import json
import re
import shutil
import statistics
import tempfile
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "examples/add-example-310p3"
SPEC = importlib.util.spec_from_file_location("reproduce", CASE / "reproduce.py")
app = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(app)
RECORD = yaml.safe_load((ROOT / ".agents/experiments/exp-20261217-add-example-310p3.yaml")
                        .read_text(encoding="utf-8"))


def event_table(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("|") and line.endswith("5/5 |"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            rows.append((int(cells[0]), [float(t) for t in cells[2:7]], float(cells[7])))
    return rows


class Reproduction(unittest.TestCase):
    def test_hashes_and_inputs_match_original_record(self):
        env = RECORD["environment"]
        self.assertEqual(app.REVISION, env["source"].split("@")[1])
        for name, key in [("winner.patch", "winner_patch_sha256"),
                          ("inputs/profile_adapter.py", "adapter_sha256"),
                          ("inputs/runner_add_example.cpp", "runner_source_sha256"),
                          ("inputs/campaign.json", "campaign_sha256")]:
            self.assertEqual(app.sha(CASE / name), env[key])
        self.assertEqual(app.verify(), [f"fp32-{n}" for n in RECORD["protocol"]["cases"]])

    def test_full_reports_reproduce_scores_and_means(self):
        zh = event_table(CASE / "skill-verification-report.md")
        self.assertEqual(zh, event_table(CASE / "skill-verification-report.en.md"))
        self.assertEqual([num for num, _, _ in zh], list(range(1, 10)))
        spec = json.loads((CASE / "inputs/campaign.json").read_bytes())
        for _, times, score in zh:
            self.assertEqual(len(times), 5)
            ratios = []
            for t, case in zip(times, spec["cases"]):
                b, target = 0.7 * case["baseline_us"], case["target_us"]
                self.assertGreater(t + b - 2 * target, 0)
                ratios.append((b - target) / (t + b - 2 * target))
            self.assertAlmostEqual(50 + 50 * statistics.mean(ratios), score, delta=0.00005)
        results = RECORD["evidence"]
        baseline = [zh[n - 1][1] for n in (1, 3, 6)]
        winner = [zh[n - 1][1] for n in (5, 7)]
        self.assertEqual(baseline[1:], results["cycle_3"]["parent_us"])
        self.assertEqual(winner, results["cycle_3"]["candidate_us"])
        before, after = [statistics.mean(t for row in group for t in row)
                         for group in (baseline, winner)]
        self.assertAlmostEqual(before, 53.648, places=3)
        self.assertAlmostEqual(after, 47.119, places=3)
        self.assertAlmostEqual(100 * (1 - after / before), 12.17, places=2)
        published = results["publication"]
        self.assertAlmostEqual(min(zh[4][2], zh[6][2]), published["official_score"], places=4)
        self.assertLess(published["official_score"], spec["target_score"])
        self.assertFalse(published["target_achieved"])

    def test_local_binary_pins_are_isolated_and_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            copy = Path(temp) / "case"
            shutil.copytree(CASE, copy)
            inputs = copy / "inputs"
            (inputs / "profile_runner").write_bytes(b"synthetic binary for hash test")
            app.pin_local_runner(inputs)
            new = json.loads((inputs / "campaign.json").read_bytes())
            orig = json.loads((CASE / "inputs/campaign.json").read_bytes())
            self.assertNotEqual(new["adapter_sha256"], orig["adapter_sha256"])
            self.assertEqual(new["adapter_sha256"], app.sha(inputs / "profile_adapter.py"))
            self.assertEqual(new, dict(orig, adapter_sha256=new["adapter_sha256"]))
            with self.assertRaisesRegex(ValueError, "changed case file"):
                app.verify(copy)
            app.verify()

    def test_different_report_cannot_borrow_a_profile(self):
        ids = app.verify()
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "example.json"
            summary = Path(temp) / "summary.json"
            rows = [{"case_id": key, "passed": True, "elapsed_us": 10} for key in ids]
            report.write_text(json.dumps({"cases": rows}))
            cases = [{"N": n, "samples": 20} for n in RECORD["protocol"]["cases"]]
            summary.write_text(json.dumps(dict(report=report.name, report_sha256=app.sha(report),
                                               cases=cases)))
            self.assertEqual(app.check_measurement(report, summary, ids), [10] * 5)
            rows[1]["elapsed_us"] += 1
            report.write_text(json.dumps({"cases": rows}))
            with self.assertRaisesRegex(ValueError, "another report"):
                app.check_measurement(report, summary, ids)

    def test_all_relative_report_links_resolve(self):
        for path in CASE.glob("*.md"):
            for link in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
                if not link.startswith("https://"):
                    self.assertTrue((path.parent / link).is_file(), (path, link))


if __name__ == "__main__":
    unittest.main()
