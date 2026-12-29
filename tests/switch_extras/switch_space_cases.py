"""Local feasibility and search contracts. No performance labels are synthesized."""

from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_space as space
finally:
    sys.path.pop(0)


class SpaceTests(unittest.TestCase):
    def setUp(self):
        self.case = json.loads((ROOT / "configs/switch_joint.json").read_text(encoding="utf-8"))
        self.base = self.case["baseline"]

    def check_rejection(self, reason, **changes):
        info = space.estimate(self.case, dict(self.base, **changes))
        self.assertFalse(info["feasible"])
        self.assertEqual(info["reason"], reason)

    def test_reviewed_dimensions_and_identity_only(self):
        evidence = self.case["evidence"]
        path = ROOT / evidence["source"]
        raw = path.read_text(encoding="utf-8")
        review = json.loads((ROOT / ".agents/lesson-review.json").read_text(encoding="utf-8"))
        record = yaml.safe_load(raw)
        self.assertEqual(sha256(raw.encode()).hexdigest(), evidence["sha256"])
        self.assertEqual(review[path.stem]["sha256"], evidence["sha256"])
        self.assertEqual((review[path.stem]["state"], record["decision"]), ("adopted", "accepted"))
        env, model = record["environment"], self.case["model"]
        self.assertEqual(model["name"], env["model"])
        self.assertEqual(model["config_sha256"], env["model_config_sha256"])
        self.assertEqual(model["weight_index_sha256"], env["weight_index_sha256"])
        self.assertEqual(model["dtype"], env["dtype_or_quantization"])
        self.assertEqual(self.case["hardware"]["soc"], env["hardware_topology"]["soc"])
        for key in ("tp", "max_num_batched_tokens"):
            self.assertEqual(self.base[key], env["runtime_topology"][key])
        protocol = record["protocol"]["workloads"]
        self.assertEqual(
            [(w["input_tokens"], w["batch"], w["output_tokens"]) for w in self.case["workloads"]],
            list(
                product(
                    protocol["input_per_request"],
                    protocol["batch"],
                    [protocol["output_per_request"]],
                )
            ),
        )

    def test_design_covers_workloads_without_mutation(self):
        original = deepcopy(self.case)
        result = space.enumerate_space(self.case)
        self.assertEqual(result, space.enumerate_space(self.case))
        self.assertEqual(original, self.case)
        self.assertTrue(result["truncated"])
        self.assertFalse(result["deployment_permitted"])
        self.assertEqual(result["evaluated"], self.case["max_trials"])
        self.assertEqual(
            result["evaluated"], sum(result["rejected"].values()) + result["accepted_before_limit"]
        )
        choices = result["candidates"]
        self.assertNotIn(self.base, choices)
        self.assertIn(dict(self.base, tp=2, dp=2, batch=16), choices)
        self.assertIn(dict(self.base, tp=2, pp=2), choices)
        self.assertGreaterEqual(min(len({a[k] for a in choices}) for k in space.AXES), 2)
        self.assertEqual(len({tuple(c[k] for k in space.AXES) for c in choices}), len(choices))
        self.assertEqual(len(result["estimates"]), len(choices))
        for cfg, est in zip(choices, result["estimates"]):
            self.assertEqual(est, space.estimate(self.case, cfg))
            self.assertTrue(est["feasible"])
            self.assertGreaterEqual(est["headroom_gib"], 0)
            for w in self.case["workloads"]:
                self.assertGreaterEqual(
                    cfg["max_model_len"], w["input_tokens"] + w["output_tokens"]
                )
                self.assertGreaterEqual(
                    min(cfg["batch"] * cfg["dp"], cfg["concurrency"]), w["batch"]
                )

    def test_no_context_or_scheduler_shortcuts(self):
        self.check_rejection("context", max_model_len=8192)
        self.check_rejection("context", max_model_len=8208, mtp=1)
        self.check_rejection("context", max_model_len=262145)
        self.check_rejection("workload_batch", batch=16)
        self.check_rejection("workload_batch", concurrency=31)
        self.check_rejection("scheduler_capacity", max_num_seqs=31)
        self.check_rejection("token_budget", prefill_chunk=8065)
        self.check_rejection("token_budget", max_num_batched_tokens=63, prefill_chunk=32, mtp=1)
        self.assertTrue(space.estimate(self.case, dict(self.base, max_model_len=8208))["feasible"])
        self.case["workloads"][-1]["weight"] = 1e-10
        self.case["workloads"][-1]["output_tokens"] = 1025
        with self.assertRaisesRegex(ValueError, "baseline: context"):
            space.enumerate_space(self.case)

    def test_topology_and_plugin_restrictions(self):
        self.check_rejection("devices", dp=2)
        self.check_rejection("mtp_layout", pp=2, tp=2, mtp=1)
        self.case["hardware"]["allow_pp"] = False
        self.check_rejection("links", pp=2, tp=2)
        self.case["limits"].update(dp1_only=True, pp1_only=True, allow_prefix_cache=False)
        self.check_rejection("plugin_topology", dp=2, tp=2)
        self.check_rejection("plugin_topology", pp=2, tp=2)
        self.check_rejection("disabled_prefix_cache", prefix_cache=1)
        self.case["hardware"]["tp_group_size"] = 2
        self.check_rejection("links")
        with self.assertRaisesRegex(ValueError, "baseline: links"):
            space.enumerate_space(self.case)

    def test_freeze_axes_and_keep_local_contrasts(self):
        self.case["limits"].update(
            allow_tp=False,
            allow_dp=False,
            allow_pp=False,
            allow_graph=False,
            allow_mtp=False,
            allow_gdn=False,
        )
        rows = space.enumerate_space(self.case)["candidates"]
        self.assertIn(dict(self.base, prefix_cache=1), rows)
        for row in rows:
            for key in ("tp", "dp", "pp", "graph", "mtp", "gdn"):
                self.assertEqual(row[key], self.base[key])

    def test_model_dimensions(self):
        d = self.case["model"]["structure"]
        d["num_key_value_heads"] = 3
        self.check_rejection("tp_sharding")
        d.update(num_key_value_heads=4, linear_num_key_heads=3)
        self.check_rejection("linear_sharding")
        d.update(linear_num_key_heads=16, num_hidden_layers=63, full_layers=15)
        self.check_rejection("pp_sharding", tp=2, pp=2)
        d.update(full_layers=63, linear_layers=0, mtp_layers=0)
        self.check_rejection("no_linear_attention", gdn=1)
        self.check_rejection("mtp_layout", mtp=1)

    def test_rank_memory_and_reserve(self):
        ref = space.estimate(self.case, self.base)
        pair = space.estimate(self.case, dict(self.base, tp=2, dp=2))
        self.assertAlmostEqual(ref["kv_required_gib"] * 2, pair["kv_required_gib"])
        self.assertGreater(pair["weights_gib"], ref["weights_gib"])
        self.assertGreater(ref["state_gib"], 0)
        for flag in ("mtp", "prefix_cache"):
            alt = space.estimate(self.case, dict(self.base, **{flag: 1}))
            self.assertGreater(alt["kv_required_gib"], ref["kv_required_gib"])
        self.check_rejection("kv_capacity", kv_cache_gib=4)
        self.case["hardware"]["hbm_gib"] = ref["peak_gib"] + 5.99
        self.check_rejection("hbm")
        self.case["model"]["dtype"] = "FP32"
        self.assertEqual(
            space.estimate(self.case, self.base)["weights_gib"], 2 * ref["weights_gib"]
        )

    def test_small_grid_and_candidate_cap(self):
        self.case["max_candidates"] = 6
        choices = space.enumerate_space(self.case)["candidates"]
        self.assertEqual(len(choices), 6)
        self.assertTrue(any(c["dp"] == 2 and c["tp"] == 2 for c in choices))
        self.assertTrue(any(c["pp"] == 2 for c in choices))
        self.case["space"] = {k: [v] for k, v in self.base.items()}
        self.assertEqual(space.enumerate_space(self.case)["evaluated"], 0)
        self.case["space"].update(tp=[2, 4], dp=[1, 2], graph=[1])
        result = space.enumerate_space(self.case)
        self.assertFalse(result["truncated"])
        self.assertEqual(result["evaluated"], 4)
        self.assertEqual(len(result["candidates"]), 3)
        self.assertEqual(result["rejected"], {"devices": 1})

    def test_bad_domains_and_malformed_inputs(self):
        for where, key, bad in [
            (self.case, "max_trials", 4097),
            (self.case, "max_candidates", 0),
            (self.case["space"], "graph", [False, 1]),
            (self.case["space"], "tp", [1, 1]),
            (self.case["space"], "kv_cache_gib", []),
            (self.base, "batch", 0),
            (self.case["model"], "dtype", "unknown"),
            (self.case["hardware"], "hbm_gib", float("inf")),
            (self.case["workloads"][0], "weight", float("nan")),
            (self.case["limits"], "dp1_only", 1),
        ]:
            original, where[key] = where[key], bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                space.enumerate_space(self.case)
            where[key] = original


if __name__ == "__main__":
    unittest.main()
