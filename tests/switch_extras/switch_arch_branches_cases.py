"""Synthetic hybrid configuration changes and reviewed component choices on CPU."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import switch_aux_signature_cases as fixtures

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    from switch_hybrid_layout import _full
    from switch_planner import cover


class BranchReuse(unittest.TestCase):
    def setUp(self):
        self.fx = fixtures.AuxiliarySignatures()
        self.fx.setUp()
        self.addCleanup(self.fx.doCleanups)
        self.fx.config["language_model_only"] = False
        self.fx.config["text_config"].update(hidden_act="silu", attn_output_gate=True)

    def test_linear_convolution_does_not_force_an_attention_rewrite(self):
        text = self.fx.config["text_config"]
        delta = dict(linear_conv_kernel_dim=5)
        original, changed = {}, {}
        _full(original.__setitem__, "", text, True)
        _full(changed.__setitem__, "", dict(text, **delta), True)
        self.assertEqual(original, changed)
        result = self.fx.compare(text=delta)
        self.fx.assert_changes(result, "linear_attention", "cache", "mtp")

    def test_full_attention_dimensions_do_not_change_the_recurrent_projection(self):
        for delta in (dict(num_attention_heads=8), dict(num_key_value_heads=1), dict(head_dim=32)):
            with self.subTest(delta=delta):
                result = self.fx.compare(text=delta)
                self.fx.assert_changes(result, "attention", "cache", "mtp")
        for delta in (dict(linear_num_key_heads=1), dict(linear_value_head_dim=32)):
            with self.subTest(delta=delta):
                result = self.fx.compare(text=delta)
                self.fx.assert_changes(result, "linear_attention", "cache", "mtp")

    def test_shared_and_unclassified_settings_remain_conservative(self):
        for delta in (dict(rms_norm_eps=1e-6), dict(linear_unreviewed=True)):
            with self.subTest(delta=delta):
                result = self.fx.compare(text=delta)
                self.fx.assert_changes(result, "attention", "linear_attention", "cache", "mtp")

    def test_recurrent_bundle_keeps_the_cheaper_reviewed_kv_path(self):
        result = self.fx.compare(text=dict(linear_conv_kernel_dim=5))
        # A reviewed bundle can adapt the recurrent path independently of K/V.
        recurrent = ["linear_attention", "cache", "mtp", "ffn", "vision"]
        catalog = dict(
            reviewed=True,
            evidence="synthetic estimate only",
            cost_unit="hours",
            source_sha256=result["source"]["sha256"],
            target_sha256=result["target"]["sha256"],
            interactions=[],
            options=dict(
                keep_kv=dict(mode="reuse", covers=["attention"], cost=0.1),
                rewrite_attention=dict(mode="new", covers=["attention"], cost=2),
                verify_runtime=dict(mode="adapt", covers=["model", "graph"], cost=1),
                keep_rest=dict(mode="reuse", covers=recurrent, cost=0.5),
                adapt_gdn=dict(mode="adapt", covers=recurrent, cost=1),
            ),
        )
        reviewed = fixtures.arch.build_architecture(self.fx.source, self.fx.target, catalog)
        choice = cover(**reviewed["graph"])
        self.assertAlmostEqual(choice["cost"], 2.1)
        self.assertCountEqual(choice["selected"], ["keep_kv", "adapt_gdn", "verify_runtime"])

    def test_wrapper_feed_forward_settings_reach_both_ffn_and_mtp(self):
        for delta in (dict(hidden_act="gelu"), dict(intermediate_size=128)):
            with self.subTest(delta=delta):
                result = self.fx.compare(wrapper=delta)
                self.assertIn("ffn", result["changed"])
                self.assertIn("mtp", result["changed"])
                self.assertEqual(result["excluded"]["keep-ffn"], ["ffn"])
                with self.assertRaisesRegex(ValueError, "ffn"):
                    self.fx.compare(wrapper=delta, missing="ffn")

    def test_language_only_switch_requires_a_vision_review(self):
        result = self.fx.compare(wrapper=dict(language_model_only=True))
        self.fx.assert_changes(result, "vision")
        with self.assertRaisesRegex(ValueError, "vision"):
            self.fx.compare(wrapper=dict(language_model_only=True), missing="vision")

    def test_invalid_linear_head_grouping_rejected_before_solving(self):
        with self.assertRaisesRegex(ValueError, "heads?|GDN"):
            self.fx.compare(text=dict(linear_num_value_heads=3))


if __name__ == "__main__":
    unittest.main()
