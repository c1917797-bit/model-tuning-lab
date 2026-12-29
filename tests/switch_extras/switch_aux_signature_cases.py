"""MTP and vision reuse checks on isolated configuration files only."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    import switch_arch as arch
finally:
    sys.path.pop(0)


class AuxiliarySignatures(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.source = Path(work.name) / "source.json"
        self.target = Path(work.name) / "target.json"
        self.config = dict(
            model_type="qwen3_5",
            image_token_id=104,
            video_token_id=105,
            vision_start_token_id=106,
            vision_end_token_id=107,
            vision_config=dict(depth=2, patch_size=16),
            text_config=dict(
                model_type="qwen3_5_text",
                hidden_size=64,
                intermediate_size=96,
                vocab_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                layer_types=["linear_attention", "full_attention"],
                linear_num_key_heads=2,
                linear_num_value_heads=4,
                linear_key_head_dim=16,
                linear_value_head_dim=16,
                linear_conv_kernel_dim=4,
                mtp_num_hidden_layers=1,
                mtp_use_dedicated_embeddings=False,
            ),
        )

    def inspect(self, value):
        self.target.write_text(json.dumps(value), encoding="utf-8")
        return arch.inspect_config(self.target)

    def compare(self, *, wrapper=None, text=None, missing=None):
        self.source.write_text(json.dumps(self.config), encoding="utf-8")
        target = deepcopy(self.config)
        target.update(wrapper or {})
        target["text_config"].update(text or {})
        dst = self.inspect(target)
        options = {}
        for node in dst["nodes"]:
            options["keep-" + node] = dict(mode="reuse", covers=[node], cost=0)
            if node != missing:
                options["adapt-" + node] = dict(mode="adapt", covers=[node], cost=1)
        return arch.build_architecture(
            self.source,
            self.target,
            dict(
                source_sha256=arch.inspect_config(self.source)["sha256"],
                target_sha256=dst["sha256"],
                cost_unit="hours",
                evidence="offline fixture",
                reviewed=True,
                interactions=[],
                options=options,
            ),
        )

    def assert_changes(self, result, *affected):
        expected = {"model", "graph", *affected}
        self.assertEqual(set(result["changed"]), expected)
        self.assertEqual(result["excluded"], {"keep-" + n: [n] for n in expected})
        for node in set(result["target"]["nodes"]) - expected:
            self.assertIn("keep-" + node, result["graph"]["options"])

    def test_conflicting_mtp_depth_or_sharing_cannot_silently_pick_one(self):
        for root, nested in (
            (dict(mtp_num_hidden_layers=2), {}),
            (dict(num_nextn_predict_layers=0), {}),
            ({}, dict(num_nextn_predict_layers=3)),
            (dict(mtp_use_dedicated_embeddings=True), {}),
            (dict(tie_word_embeddings=False), dict(tie_word_embeddings=True)),
            (
                dict(share_embedding_and_output_weights=False),
                dict(share_embedding_and_output_weights=True),
            ),
        ):
            with self.subTest(root=root, nested=nested), self.assertRaisesRegex(ValueError, "mtp"):
                self.compare(wrapper=root, text=nested)
        same = self.compare(wrapper=dict(num_nextn_predict_layers=1))
        self.assertEqual(same["target"]["features"]["mtp_layers"], 1)
        self.assert_changes(same, "mtp")
        for invalid in (None, True, -1):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.compare(text=dict(mtp_num_hidden_layers=invalid))

    def test_mtp_inherits_ffn_but_vision_and_attention_remain_reusable(self):
        self.assert_changes(self.compare(text=dict(intermediate_size=128)), "ffn", "mtp")
        with self.assertRaisesRegex(ValueError, "mtp"):
            self.compare(text=dict(intermediate_size=128), missing="mtp")
        self.config["model_type"] = "qwen3_5_moe"
        self.config["text_config"].update(
            model_type="qwen3_5_moe_text",
            num_experts=4,
            num_experts_per_tok=2,
            shared_expert_intermediate_size=32,
        )
        for delta in (
            dict(num_experts_per_tok=1),
            dict(shared_expert_intermediate_size=64),
            dict(norm_topk_prob=False),
        ):
            with self.subTest(delta=delta):
                self.assert_changes(self.compare(text=delta), "ffn", "mtp")

    def test_mtp_sharing_and_head_changes_do_not_invalidate_other_components(self):
        for where in ("wrapper", "text"):
            for name in ("share_embedding_and_output_weights", "shared_head", "lm_head_bias"):
                with self.subTest(where=where, field=name):
                    self.assert_changes(self.compare(**{where: {name: True}}), "mtp")

    def test_visual_token_and_interface_changes_only_invalidate_visual_path(self):
        for delta in (
            dict(image_token_id=108),
            dict(video_token_id=108),
            dict(vision_start_token_id=108),
            dict(vision_end_token_id=108),
            dict(vision_config=dict(depth=3, patch_size=16)),
            dict(image_grid_thw=[1, 2, 2]),
            dict(pixel_values_layout="NHWC"),
            dict(mm_projector_type="linear"),
            dict(spatial_merge_size=2),
            dict(merge_size=2),
            dict(processor_class="Qwen3VLProcessor"),
        ):
            with self.subTest(delta=delta):
                self.assert_changes(self.compare(wrapper=delta), "vision")
        self.assert_changes(self.compare(text=dict(video_grid_thw=[1, 2, 2])), "vision")
        with self.assertRaisesRegex(ValueError, "vision"):
            self.compare(wrapper=dict(image_token_id=108), missing="vision")

    def test_conflicting_visual_declarations_and_invalid_token_types(self):
        for delta in (
            dict(vision_config=dict(depth=4)),
            dict(image_token_id=103),
            dict(vision_end_token_id=102),
        ):
            with self.subTest(delta=delta), self.assertRaisesRegex(ValueError, "vision|token"):
                self.compare(text=delta)
        for value in (True, -1, "104"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "image_token_id"):
                self.compare(wrapper=dict(image_token_id=value))
        with self.assertRaisesRegex(ValueError, "vision"):
            self.compare(wrapper=dict(vision_config=dict(image_token_id=108)))

    def test_explicit_null_wrapper_cannot_hide_a_nested_vision_change(self):
        self.config["vision_config"] = None
        self.config["text_config"]["vision_config"] = {}
        self.assert_changes(self.compare(text=dict(vision_config=dict(depth=2))), "vision")

    def test_unrelated_fields_and_absent_auxiliary_paths(self):
        self.assert_changes(self.compare(wrapper=dict(transformers_version="next")))
        self.assert_changes(self.compare(text=dict(unreviewed_feature=[])))
        self.config["vision_config"] = {}
        for key in (
            "image_token_id",
            "video_token_id",
            "vision_start_token_id",
            "vision_end_token_id",
        ):
            del self.config[key]
        self.assertIn("vision", self.inspect(self.config)["nodes"])
        self.config.pop("vision_config")
        self.config["text_config"].update(mtp_num_hidden_layers=0, num_nextn_predict_layers=0)
        result = self.compare(text=dict(intermediate_size=128))
        self.assert_changes(result, "ffn")
        self.assertTrue({"mtp", "vision"}.isdisjoint(result["target"]["nodes"]))
