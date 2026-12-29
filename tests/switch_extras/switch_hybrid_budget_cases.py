"""Per-rank capacity checks with isolated logical cache fixtures."""

from itertools import combinations
import json
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_space as space
finally:
    sys.path.pop(0)


class HybridBudgetTests(unittest.TestCase):
    def setUp(self):
        self.case = json.loads((ROOT / "configs/switch_joint.json").read_text(encoding="utf-8"))
        self.model = self.case["model"]
        self.dims = self.model["structure"]
        self.base = self.case["baseline"]

    def estimate(self, **changes):
        return space.estimate(self.case, dict(self.base, **changes))

    def test_one_speculative_slot_is_not_a_layer_count(self):
        one = self.estimate(mtp=1, kv_cache_gib=8)
        self.assertTrue(one["feasible"])
        self.dims["mtp_layers"] = 2  # synthetic variant, same number of draft slots
        two = self.estimate(mtp=1, kv_cache_gib=8)
        self.assertFalse(two["feasible"])
        self.assertEqual(two["reason"], "kv_capacity")
        self.assertEqual(two["cache_bytes"]["mtp"], 2 * one["cache_bytes"]["mtp"])
        self.assertEqual(two["cache_bytes"]["recurrent"], one["cache_bytes"]["recurrent"])
        self.assertEqual(self.estimate()["cache_bytes"]["mtp"], 0)
        self.assertEqual(self.estimate(mtp=1, tp=2, pp=2)["reason"], "mtp_layout")

    def test_unknown_order_bounds_the_heaviest_possible_stage(self):
        self.assertTrue(self.estimate(tp=2, pp=2, kv_cache_gib=11)["feasible"])
        unknown = self.estimate(tp=2, pp=2, kv_cache_gib=8)
        self.assertFalse(unknown["feasible"])
        self.assertIsNone(unknown["cache_stage"]["index"])
        self.model["layer_types"] = (["linear_attention"] * 3 + ["full_attention"]) * 16
        even = self.estimate(tp=2, pp=2, kv_cache_gib=8)
        self.assertTrue(even["feasible"])
        self.assertEqual(even["cache_stage"]["full_layers"], 8)
        self.assertEqual(even["cache_stage"]["linear_layers"], 24)
        self.model["layer_types"].sort(reverse=True)
        skew = self.estimate(tp=2, pp=2, kv_cache_gib=8)
        self.assertEqual(skew["cache_stage"]["index"], 1)
        self.assertFalse(skew["feasible"])
        self.assertEqual(skew["cache_bytes"], unknown["cache_bytes"])

    def test_unknown_order_matches_exhaustive_max_in_both_directions(self):
        self.dims.update(num_hidden_layers=6, full_layers=2, linear_layers=4)
        for dim in (16, 512):
            with self.subTest(head_dim=dim):
                self.dims.update(linear_key_head_dim=dim, linear_value_head_dim=dim)
                expected = self.estimate(tp=2, pp=2)["cache_bytes"]["total"]
                outcomes = []
                for indices in combinations(range(6), 2):
                    self.model["layer_types"] = [
                        "full_attention" if i in indices else "linear_attention" for i in range(6)
                    ]
                    outcomes.append(self.estimate(tp=2, pp=2)["cache_bytes"]["total"])
                self.assertEqual(expected, max(outcomes))
                self.assertGreater(max(outcomes), min(outcomes))
                del self.model["layer_types"]

    def test_layout_mismatch_is_not_silently_discarded(self):
        for bad in (None, [], ["full_attention"] * 64, ["linear_attention"] * 48 + ["other"] * 16):
            with self.subTest(layout=bad), self.assertRaisesRegex(ValueError, "layer_types"):
                self.model["layer_types"] = bad
                self.estimate()

    def test_dp_never_divides_state_and_tp_shards_each_head_family(self):
        base = self.estimate()
        other = self.estimate(tp=2, dp=2, batch=16)
        self.assertEqual(other["cache_bytes"], self.estimate(tp=2)["cache_bytes"])
        for key in ("conv", "recurrent", "kv", "total"):
            self.assertEqual(other["cache_bytes"][key], 2 * base["cache_bytes"][key])
        self.assertEqual(base["cache_bytes"]["conv"], 48 * 32 * 4 * (2 * 4 + 12) * 128 * 2)
        self.assertEqual(base["cache_bytes"]["recurrent"], 48 * 32 * 12 * 128 * 128 * 4)
        self.assertEqual(base["cache_bytes"]["kv"], 16 * 2 * 32 * 9216 * 256 * 2)
        self.assertEqual(self.estimate(gdn=1)["cache_bytes"], base["cache_bytes"])
        self.assertEqual(self.estimate(prefix_cache=1)["cache_bytes"], base["cache_bytes"])
        self.assertGreater(self.estimate(prefix_cache=1)["kv_required_gib"], base["kv_required_gib"])

    def test_tiny_next_with_all_experts_single_rank(self):
        self.model.update(
            architecture="qwen3_next", dtype="FP32", parameter_count=50000,
            layer_types=["linear_attention", "full_attention", "linear_attention"],
        )
        self.dims.update(
            num_hidden_layers=3, full_layers=1, linear_layers=2, hidden_size=32, head_dim=8,
            num_attention_heads=4, num_key_value_heads=2, linear_num_key_heads=2,
            linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=4,
            linear_conv_kernel_dim=4, mtp_layers=0, num_experts=4,
        )
        self.case["workloads"] = [dict(batch=1, input_tokens=8, output_tokens=7, weight=1)]
        self.base.update(tp=1, batch=1, concurrency=1, max_model_len=15, max_num_seqs=1)
        result = self.estimate()
        self.assertTrue(result["feasible"])
        counts = result["cache_bytes"]
        for key, shape in (
            ("kv", (2, 1, 2, 16, 8)),  # K and V, round 15 up to a 16-token block.
            ("conv", (2, 1, 48, 4)),
            ("recurrent", (2, 1, 4, 8, 4)),
        ):
            t = torch.empty(shape, dtype=torch.float32, device="cpu")
            self.assertEqual(counts[key], t.numel() * t.element_size())
        self.assertEqual(counts["total"], sum(counts[k] for k in ("kv", "conv", "recurrent")))
        self.assertEqual(self.estimate(dp=2)["weights_gib"], result["weights_gib"])
        self.assertEqual(self.estimate(tp=2)["reason"], "expert_placement")
        self.assertEqual(self.estimate(pp=2)["reason"], "expert_placement")
        self.model["architecture"] = "qwen3_moe"
        with self.assertRaisesRegex(ValueError, "MoE"):
            self.estimate()


if __name__ == "__main__":
    unittest.main()
