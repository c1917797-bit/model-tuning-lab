"""The lesson, experimental decision and admissible training data are distinct."""

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import check_skill_acceptance as routing
    import skill_evolution as lessons
    import switch_loop
    import switch_memory
finally:
    sys.path.pop(0)


class SwitchLessons(unittest.TestCase):
    def test_controller_retrieves_reviewed_guidance_before_planning(self):
        catalog = routing.catalog()
        for request, name in (
            ("快速换模决策", "ascend-inference-tuning-loop"),
            ("沉淀换模成功与失败经验", "mst-experience-ingestion"),
        ):
            self.assertEqual(routing.select(catalog, request, "scripts/switch_loop.py"), [name])
        for mode, task in (("joint", "model switch joint Qwen3.8-27B"),
                           ("projection", "model switch loop CPU reference")):
            _, hits = switch_loop.route(dict(mode=mode, task=task))
            self.assertIn("switch-first", hits)
        with self.assertRaisesRegex(ValueError, "historical reuse blocked"):
            switch_loop.route(dict(mode="joint", task="第3层KV行分块 exp-20261229-switch-cch910"))

    def test_ledger_adopts_the_method_only(self):
        history = {r["id"]: r for r in switch_memory.inventory()}
        for name, verdict, screens in (
            ("barriers", "accepted", 2),
            ("cch910", "rejected", 6),
            ("engine", "inconclusive", 5),
            ("gdn-controls", "rejected", 0),
        ):
            row = history["exp-20261229-switch-" + name]
            self.assertEqual((row["review"], row["decision"]), ("adopted", verdict))
            self.assertEqual(len(row["screening_only"]), screens)
            self.assertEqual(row["samples"], [])

    def test_block_only_the_claim_on_the_original_experiment(self):
        rules = json.loads((ROOT / lessons.POLICY).read_bytes())["rules"]
        for name, query, claim in (
            ("barriers", "第3层KV同步次数", "model-speedup"),
            ("engine", "TP4八题分组", "deploy"),
            ("cch910", "第3层KV行分块", "reuse"),
            ("gdn-controls", "GDN Prefill", "accept"),
        ):
            experiment = "exp-20261229-switch-" + name
            for suffix, purpose, stop in (
                ("", claim, True),
                (".yaml", claim, True),
                ("-v2", claim, False),
                ("_other", claim, False),
                ("", "diagnose", False),
            ):
                task = f"{query} {experiment}{suffix}"
                with self.subTest(task=task, purpose=purpose):
                    hits = lessons.match(rules, task, purpose)
                    self.assertEqual(len(hits), 1)
                    self.assertEqual(hits[0]["blocked"], stop)
                    self.assertEqual(Path(hits[0]["source"]).stem, experiment)
