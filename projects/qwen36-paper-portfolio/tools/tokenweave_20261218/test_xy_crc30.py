"""Source and contract checks only. No inference, evaluator or synthetic timings."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import xy_crc30 as x


class SourceRoles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name).resolve()
        self.base, self.first, self.second = (home / k for k in ("base", "a", "b"))
        self.paths = [self.base, self.first, self.second]
        for i, folder in enumerate(self.paths):
            folder.mkdir()
            (folder / x.KERNEL).write_text(f"BLOCK = {16 << i}\n", encoding="utf-8")
        self.root = home / "results"
        self.ids = ["head", "tail"]
        self.roles = x.LocalPinnedRoles(self.root, self.paths, self.ids)

    def plan(self, number=1, stage="math"):
        cycle = self.root / "optimization" / f"cycle-{number}"
        work = cycle / stage
        work.mkdir(parents=True)
        log = self.roles.role("explore", work, json.dumps({"stage": stage}))
        self.assertIsNone(json.loads((log / "agent_usage.json").read_bytes()))
        self.assertFalse(json.loads((log / "local-role.json").read_bytes())["external_agent"])
        proposal = json.loads((work / "handoff.json").read_bytes())
        self.assertEqual(len(proposal["ideas"]), 1)
        idea = proposal["ideas"][0]
        self.assertEqual(idea["affected_case_ids"], self.ids)
        return cycle, idea

    def implement(self, cycle, idea, src):
        x.write_new(cycle / "crc-selected-contract.json",
                    dict(idea=idea, selection={"selected_idea_id": idea["id"]}))
        return self.roles.role("implement", shutil.copytree(src, cycle / "source"), "")

    def test_pinned_order_and_parent_preserved(self):
        for i, stage in enumerate(("math", "dataflow"), 1):
            cycle, idea = self.plan(i, stage)
            before = x.pin(self.paths[i-1])
            self.implement(cycle, idea, self.paths[i-1])
            self.assertEqual(x.pin(cycle / "source"), x.pin(self.paths[i]))
            self.assertEqual(x.pin(self.paths[i-1]), before)

    def test_prior_source_can_be_rejected(self):
        cycle, idea = self.plan(2, "dataflow")
        self.implement(cycle, idea, self.base)
        self.assertEqual(x.pin(cycle / "source"), x.pin(self.second))

    def test_changed_candidate_refused(self):
        cycle, idea = self.plan()
        (self.first / x.KERNEL).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "source changed"):
            self.implement(cycle, idea, self.base)

    def test_wrong_selection_refused(self):
        cycle, idea = self.plan()
        idea["affected_case_ids"].pop()
        with self.assertRaisesRegex(ValueError, "different source"):
            self.implement(cycle, idea, self.base)

    def test_unknown_ancestor_refused(self):
        cycle, idea = self.plan()
        with self.assertRaisesRegex(ValueError, "ancestor"):
            self.implement(cycle, idea, self.second)

    def test_extra_file_refused(self):
        (self.first / "evaluator.py").touch()
        with self.assertRaisesRegex(ValueError, "expected only"):
            x.pin(self.first)

    def test_duplicate_refused(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            x.LocalPinnedRoles(self.root, [self.base, self.base], self.ids)

    def test_wrong_role_and_location_refused(self):
        with self.assertRaisesRegex(ValueError, "role"):
            self.roles.role("contract", self.first, "")
        with self.assertRaisesRegex(ValueError, "workspace"):
            self.roles.role("explore", self.root / "cycle-1" / "math", "")

    def test_fresh_run_required(self):
        p = str(self.base)
        args = ["--plugin", p, "--campaign", p, "--source", p,
                "--candidate", str(self.first), "--candidate", str(self.second),
                "--reference", p, "--profile", p, "--root", str(self.root)]
        self.assertEqual(x.parse_args(args).candidate, self.paths[1:])
        self.root.mkdir()
        (self.root / "prior").touch()
        with self.assertRaisesRegex(ValueError, "fresh"):
            x.parse_args(args)

    @unittest.skipUnless(os.environ.get("XY_CRC30_PLUGIN"), "optional local plugin API")
    def test_installed_selector_and_usage_reader(self):
        import inspect
        plugin = Path(os.environ["XY_CRC30_PLUGIN"]).resolve(strict=True)
        sys.path[:0] = [str(plugin), str(plugin / "evo_optimization" / "src")]
        self.addCleanup(sys.path.__delitem__, slice(0, 2))
        from campaign_foundation.agent_runner import read_role_usage
        from campaign_foundation.staged import StagedOptimization, OptimizationConfig
        from campaign_foundation.staged_plans import code_first_select
        from campaign_foundation.standalone_steps import StandaloneSteps
        self.assertIn("adapter", inspect.signature(StagedOptimization).parameters)
        self.assertTrue(hasattr(StandaloneSteps, "evaluate"))
        OptimizationConfig.load(plugin / "config" / "optimization.json")
        cycle, idea = self.plan()
        from types import SimpleNamespace
        # Exercise only the actual single-idea selector. No clock values are read.
        identity = SimpleNamespace(case_ids=self.ids, rows=[
            ([[length, 256]], ["bfloat16"], {}) for length in (256, 257)
        ])
        _, selection = code_first_select(dict(ideas=[idea]), identity, {}, {})
        self.assertEqual(selection["idea"], idea)
        x.write_new(cycle / "crc-selected-contract.json", selection)
        log = self.roles.role("implement", shutil.copytree(self.base, cycle / "source"), "")
        self.assertIsNone(read_role_usage(log))
        self.assertEqual(x.pin(cycle / "source"), x.pin(self.first))


if __name__ == "__main__":
    unittest.main()
