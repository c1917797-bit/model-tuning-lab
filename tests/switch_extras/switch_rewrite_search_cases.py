"""Bounded minimal-change repairs must keep the original workload and device count."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from switch_rewrite_metrics_cases import sample_plan

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    import switch_rewrite_search as search
    import switch_rewrite_capacity as capacity


class Repair(unittest.TestCase):
    def setUp(self):
        self.p = sample_plan(primary=320, extra=37)
        for arm in self.p["arms"].values():
            arm["devices"] = 4
        self.p["max_tokens"] = 512
        self.case = json.loads((ROOT / "configs/switch_joint.json").read_bytes())
        self.cfg = self.case["baseline"]
        self.tokens = dict(
            max_position_embeddings=262144,
            requests={key: dict(input_tokens=1024) for key in self.p["prompts"]},
        )

    def run_search(self):
        before = deepcopy((self.p, self.case, self.tokens))
        trial = search.suggest(self.p, self.tokens, self.case, self.cfg)
        self.assertEqual(before, (self.p, self.case, self.tokens))
        self.assertFalse(
            trial["measured"] or trial["device_requested"] or trial["deployment_permitted"]
        )
        if trial["changes"]:
            candidate = dict(self.cfg, **trial["changes"])
            report = capacity.inspect(self.p, self.tokens, self.case, candidate)
            self.assertTrue(report["feasible"])
            self.assertEqual(candidate["tp"] * candidate["dp"] * candidate["pp"], 4)
            self.assertEqual([r["batch"] for r in report["batches"]], [1, 5, 8, 16])
            self.assertEqual(trial["verified_capacity_sha256"], search.digest(report))
        return trial

    def test_smallest_repair_and_no_silent_change(self):
        trial = self.run_search()
        self.assertEqual(trial["changes"], {"max_num_batched_tokens": 16384})
        self.assertEqual(trial["changed_axes"], 1)
        self.assertEqual(trial["worst_step_headroom"], 0)
        self.cfg.update(max_num_batched_tokens=16384)
        self.assertEqual(self.run_search()["status"], "keep_configuration")

    def test_joint_tp_dp_keeps_the_card_count(self):
        self.case["space"] = {"tp": [2, 4], "dp": [1, 2], "pp": [1]}
        self.cfg.update(max_num_batched_tokens=8192, kv_cache_gib=24)
        trial = self.run_search()
        self.assertEqual(trial["changes"], {"tp": 2, "dp": 2})
        self.assertEqual(trial["changed_axes"], 2)

    def test_budget_and_no_solution_are_separate(self):
        self.case.update(space={"max_num_batched_tokens": [4096, 8192]}, max_trials=1)
        self.assertEqual(self.run_search()["status"], "budget_exhausted")
        self.case["max_trials"] = 2
        self.assertEqual(self.run_search()["status"], "no_feasible_configuration_in_domains")
        self.case["space"] = {"prefill_chunk": [256]}
        self.assertEqual(self.run_search()["changes"], {"prefill_chunk": 256})
        self.case["chunked_prefill"] = False
        self.assertIsNone(self.run_search()["changes"])

    def test_cannot_restore_capacity_by_hiding_tail_or_enabling_cache(self):
        key = list(self.p["prompts"])[-1]
        self.tokens["requests"][key]["input_tokens"] = 9000
        self.case["space"] = {
            "max_num_batched_tokens": [16384],
            "prefix_cache": [1],
            "max_model_len": [9216, 12288],
        }
        result = self.run_search()
        self.assertEqual(
            result["changes"], {"max_num_batched_tokens": 16384, "max_model_len": 12288}
        )
        self.assertIn("context", result["rejected"])
        self.assertIn("fixed_protocol", result["rejected"])
