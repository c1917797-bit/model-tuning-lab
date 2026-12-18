"""CPU contract checks for quick A/B trials and historical case boundaries."""
import hashlib
import importlib.util
from io import StringIO
from pathlib import Path
import re
import tempfile
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "examples/aclnn-quickstart"
STUDY = ROOT / "examples/add-example-310p3/host-sync"
RECORD = ROOT / ".agents/experiments/exp-20261218-add-example-host-sync.yaml"


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


quick = module(GUIDE / "compare.py")
study = module(STUDY / "study.py")


class QuickStart(unittest.TestCase):
    def setUp(self):
        self.rows = [f"tail,{r},{mode},{i},{t}\n"
                     for r, order in enumerate(("AB", "BA")) for mode in order
                     for i, t in enumerate([10, 10] if mode == "A" else [5, 7])]

    def test_reverse_order_and_paired_summary(self):
        data = quick.read_blocks(self.rows, ["tail"], 2, 2)
        result = quick.summarize([(data["tail", r, "A"], data["tail", r, "B"])
                                  for r in range(2)])
        self.assertAlmostEqual(result["drop_pct"], 40)
        self.assertEqual((result["mean_wins"], result["p95_wins"]), (2, 2))
        self.assertAlmostEqual(quick.p95([5, 7]), 6.9)
        noisy = quick.summarize([([10, 10], [5, 5]), ([20, 20], [22, 22])])
        self.assertEqual(noisy["mean_wins"], 1)
        self.assertAlmostEqual(noisy["drop_pct"], 10)

    def test_bad_trials_fail_closed(self):
        for rows in [self.rows[:-1], self.rows + self.rows[:1], self.rows[::-1],
                     self.rows[:4] * 2, self.rows[1:],
                     *[[f"tail,0,A,0,{x}\n"] + self.rows[1:] for x in ("nan", "inf", "0", "-1")]]:
            with self.assertRaises(ValueError):
                quick.read_blocks(rows, ["tail"], 2, 2)
        with self.assertRaises(ValueError):
            quick.read_blocks(StringIO(""), ["tail", "tail"], 2, 2)

    def test_guide_links_and_skill_route(self):
        skill = ROOT / ".agents/skills/ascend-operator-optimization"
        paths = [GUIDE / "README.md", STUDY / "report.md", STUDY / "README.md",
                 skill / "SKILL.md", skill / "references/standalone-310p3.md"]
        for file in paths:
            text = file.read_text(encoding="utf-8")
            self.assertEqual(text.count("```") % 2, 0)
            text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
            for link in re.findall(r"\]\(([^)# ]+)", text):
                if "://" not in link:
                    self.assertTrue((file.parent / link).exists(), (file, link))
        for file in [ROOT / "README.md", paths[3], STUDY.parent / "README.md"]:
            self.assertIn("aclnn-quickstart/README.md", file.read_text(encoding="utf-8"))

    def test_sources_match_manifest(self):
        files = set()
        for line in (STUDY / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split()
            self.assertEqual(hashlib.sha256((STUDY / name).read_bytes()).hexdigest(), digest)
            files.add(name)
        self.assertEqual(files, {"host_bench.cpp", "check_io.cpp", "check_poll.cpp",
                                 "fixed_add.hpp", "fast_add.hpp", "poll_add.hpp"})

    def test_distinct_boundaries_and_sample_totals(self):
        record = yaml.safe_load(RECORD.read_text(encoding="utf-8"))
        self.assertEqual(record["scope"]["tiling_source_sha256"], study.WINNER)
        self.assertEqual(record["protocol"]["cases"], study.DIMS)
        data = record["evidence"]
        report = (STUDY / "report.md").read_text(encoding="utf-8")
        self.assertEqual(sum(data["msprof"]["tasks_with_warmups"]), 1045)
        for group, method in [("resident", "poll_reuse"), ("transfer", "fast_reuse")]:
            total = 0
            for batch in data[group]:
                self.assertAlmostEqual(100 * (1 - batch[method] / batch["plain"]),
                                       batch["drop_pct"], delta=0.005)
                self.assertIn(f'{batch[method]:.3f}', report)
                if group == "resident":
                    pairs = 5 * batch["processes"] * batch["rounds_per_process"]
                    self.assertEqual((batch["mean_wins"], batch["p95_wins"]), (pairs, pairs))
                    total += pairs * batch["samples"]
                else:
                    self.assertLess(batch["mean_wins"], 5 * batch["rounds"])
                    total += 5 * batch["rounds"] * batch["samples"] * batch["modes"]
            self.assertEqual(total, 26400 if group == "resident" else 16000)

    def test_reject_incomplete_transfer_or_missing_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "samples.log"
            rows = []
            for n in study.DIMS:
                rows.extend([f"IO,0,{n},plain,0,1.0,2.0,3.0", f"PASS,0,{n},plain,1"])
            log.write_text("\n".join(rows))
            self.assertEqual(study.blocks(log, "plain", 1, 1, True)[0, 1024, "plain"], [6])
            for bad in (rows[:-1], rows + rows[-1:], rows[2:], rows[::-1]):
                log.write_text("\n".join(bad))
                with self.assertRaises(ValueError):
                    study.blocks(log, "plain", 1, 1, True)
