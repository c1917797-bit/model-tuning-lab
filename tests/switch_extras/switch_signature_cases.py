"""Offline component reuse decisions. No checkpoint, device or model imports."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    from switch_arch import build_architecture, inspect_config
    from switch_planner import cover
finally:
    sys.path.pop(0)


class SignatureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "old.json"
        self.target = Path(tmp.name) / "new.json"
        self.text = dict(
            model_type="qwen3_5_text", hidden_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            layer_types=["linear_attention", "full_attention"],
            linear_num_key_heads=2, linear_num_value_heads=4,
            linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4,
            attn_output_gate=True, output_gate_type="swish", partial_rotary_factor=0.25,
            rope_parameters={"partial_rotary_factor": 0.25}, mamba_ssm_dtype="float32",
            mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False,
        )
        self.base = dict(model_type="qwen3_5", text_config=self.text, vision_config={})
        self.source.write_text(json.dumps(self.base), encoding="utf-8")
        self.src = inspect_config(self.source)

    def compare(self, target, *, missing=None):
        self.target.write_text(json.dumps(target), encoding="utf-8")
        dst = inspect_config(self.target)
        options = {}
        for node in self.src["nodes"]:
            options["keep-" + node] = dict(mode="reuse", covers=[node], cost=0)
            if node != missing:
                options["adapt-" + node] = dict(mode="adapt", covers=[node], cost=1)
        catalog = dict(
            source_sha256=self.src["sha256"], target_sha256=dst["sha256"],
            cost_unit="hours", reviewed=True, evidence="fixture", options=options,
            interactions=[],
        )
        return build_architecture(self.source, self.target, catalog)

    def test_attention_and_recurrent_changes_reach_the_cover(self):
        for field, value, affected in (
            ("attn_output_gate", False, "attention"),
            ("output_gate_type", "sigmoid", "attention"),
            ("partial_rotary_factor", 0.5, "attention"),
            ("mamba_ssm_dtype", "bfloat16", "linear_attention"),
        ):
            with self.subTest(field=field):
                result = self.compare(dict(self.base, text_config=dict(self.text, **{field: value})))
                plan = cover(**result["graph"])
                for node in (affected, "model", "graph", "cache", "mtp"):
                    self.assertIn("adapt-" + node, plan["selected"])
                    self.assertEqual(result["excluded"]["keep-" + node], [node])
                for node in ("ffn", "vision"):
                    self.assertIn("keep-" + node, plan["selected"])
                self.assertEqual(plan["cost"], len(result["changed"]))

    def test_missing_state_implementation_blocks_reuse(self):
        updated = dict(self.text, mamba_ssm_dtype="bfloat16")
        with self.assertRaisesRegex(ValueError, "cache"):
            self.compare(dict(self.base, text_config=updated), missing="cache")

    def test_removing_an_explicit_value_is_a_change(self):
        updated = self.text.copy()
        del updated["partial_rotary_factor"]
        result = self.compare(dict(self.base, text_config=updated))
        self.assertIn("attention", result["changed"])
        self.assertIn("cache", result["changed"])

    def test_flat_dense_config_does_not_require_a_recurrent_path(self):
        cfg = dict(model_type="qwen3", hidden_size=64, num_hidden_layers=2,
                   num_attention_heads=4, num_key_value_heads=2)
        self.source.write_text(json.dumps(cfg), encoding="utf-8")
        self.src = inspect_config(self.source)
        self.assertEqual(self.compare(dict(cfg, _name_or_path="flat"))["changed"], [])
        result = self.compare(dict(cfg, sliding_window=128))
        self.assertEqual(set(result["changed"]), {"model", "graph", "attention", "cache"})
        self.assertNotIn("linear_attention", result["target"]["nodes"])

    def test_wrapper_and_nested_semantics_are_not_overwritten(self):
        result = self.compare(dict(self.base, attn_output_gate=False))
        self.assertIn("attention", result["changed"])
        text = dict(self.text, mtp_use_dedicated_embeddings=True)
        result = self.compare(dict(self.base, text_config=text))
        self.assertEqual(set(result["changed"]), {"model", "graph", "mtp"})
        text = dict(self.text, kv_cache_dtype="int8")
        result = self.compare(dict(self.base, text_config=text))
        self.assertIn("cache", result["changed"])
        self.assertNotIn("ffn", result["changed"])

    def test_relocation_and_version_review_remain_distinct(self):
        text = dict(self.text, _name_or_path="relocated-text")
        result = self.compare(dict(self.base, _name_or_path="relocated-root", text_config=text))
        self.assertNotEqual(result["source"]["sha256"], result["target"]["sha256"])
        self.assertEqual(result["changed"], [])
        self.assertEqual(cover(**result["graph"])["cost"], 0)
        for change in (dict(transformers_version="5.8.0.dev0"), dict(unclassified_flag=True)):
            self.assertEqual(self.compare(dict(self.base, **change))["changed"], ["model", "graph"])


if __name__ == "__main__":
    unittest.main()
