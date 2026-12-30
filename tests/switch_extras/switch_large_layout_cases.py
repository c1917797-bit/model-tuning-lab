"""Metadata counterexamples and a four-byte local payload for the shared index reader."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_large_layout as layout


BF16_BYTES = 55_562_855_904


def fixture():
    return dict(
        model_type="qwen3_5",
        tie_word_embeddings=False,
        language_model_only=False,
        text_config=dict(
            model_type="qwen3_5_text",
            vocab_size=248320,
            hidden_size=5120,
            intermediate_size=17408,
            num_attention_heads=24,
            head_dim=256,
            num_key_value_heads=4,
            attention_bias=False,
            attn_output_gate=True,
            dtype="bfloat16",
            mamba_ssm_dtype="float32",
            num_hidden_layers=64,
            layer_types=["full_attention" if i % 4 == 3 else "linear_attention" for i in range(64)],
            full_attention_interval=4,
            linear_conv_kernel_dim=4,
            linear_num_key_heads=16,
            linear_num_value_heads=48,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            max_position_embeddings=262144,
            mtp_num_hidden_layers=1,
            mtp_use_dedicated_embeddings=False,
            tie_word_embeddings=False,
        ),
        vision_config=dict(
            depth=27,
            hidden_size=1152,
            intermediate_size=4304,
            num_heads=16,
            in_channels=3,
            num_position_embeddings=2304,
            out_hidden_size=5120,
            patch_size=16,
            spatial_merge_size=2,
            temporal_patch_size=2,
            deepstack_visual_indexes=[],
        ),
    )


class Layout(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.cfg = self.root / "config.json"
        self.idx = self.root / "model.safetensors.index.json"
        self.cfg.write_text(json.dumps(fixture()))

    def index(self):
        shapes, _ = layout._shapes(fixture(), layout.checkpoint.inspect_config(self.cfg))
        mapping = {}
        for role, prefix in dict(
            text="model.language_model.", mtp="mtp.", vision="model.visual."
        ).items():
            for name in shapes[role]:
                key = name if name == "lm_head.weight" else prefix + name
                mapping[key] = f"model-{len(mapping) % 2 + 1:05d}-of-00002.safetensors"
        return dict(weight_map=mapping, metadata=dict(total_size=BF16_BYTES))

    def report(self, index):
        self.idx.write_text(json.dumps(index))
        result = layout.inspect(self.root)
        for flag in ("weights_verified", "reviewed", "device_requested", "deployment_permitted"):
            self.assertIs(result[flag], False)
        self.assertIn("need_full_inventory", result["blockers"])
        self.assertNotIn(str(self.root), json.dumps(result))
        return result

    def test_config_exposes_real_order_not_just_counts_and_round_model_size(self):
        report = layout.inspect(self.cfg)
        self.assertEqual(report, layout.inspect(self.root))
        self.assertEqual(report["status"], "config_only")
        self.assertIsNone(report["index"])
        self.assertEqual(report["layers"]["full_indices"], list(range(3, 64, 4)))
        self.assertEqual(report["layers"]["linear_attention"], 48)
        rows = report["text_examples"]
        self.assertEqual(rows["layers.3.self_attn.k_proj.weight"], [1024, 5120])
        self.assertEqual(rows["layers.3.self_attn.q_proj.weight"], [12288, 5120])
        self.assertEqual(rows["layers.0.linear_attn.conv1d.weight"], [10240, 1, 4])
        self.assertEqual(report["components"]["text"]["parameters"], 26_895_998_464)
        self.assertEqual(report["components"]["mtp"]["tensors"], 15)
        self.assertEqual(report["components"]["vision"]["tensors"], 333)
        self.assertEqual(report["estimated_parameters"], 27_781_427_952)
        self.assertEqual(report["estimated_weight_bytes"], BF16_BYTES)
        memory = report["memory"]
        self.assertEqual(memory["weight_upper_bytes"], BF16_BYTES + 96 * 48 * 2)
        self.assertEqual(memory["cache_bytes"]["kv"], 16 * 2**30)
        self.assertEqual(memory["weights_plus_cache_upper_bytes"], 72_897_661_408)
        self.assertIsNone(memory["measured_peak_bytes"])
        cfg = fixture()
        kinds = cfg["text_config"]["layer_types"]
        kinds[0], kinds[3] = kinds[3], kinds[0]
        self.cfg.write_text(json.dumps(cfg))
        self.assertEqual(layout.checkpoint.inspect_config(self.cfg)["features"]["full_layers"], 16)
        self.assertEqual(layout.inspect(self.cfg)["status"], "unsupported")

    def test_exact_key_coverage_does_not_prove_a_single_weight(self):
        result = self.report(self.index())
        self.assertEqual(result["status"], "index_keys_match")
        self.assertEqual(result["index"]["matched"], 1199)
        self.assertEqual(result["index"]["shards"], 2)
        self.assertLess(result["index"]["peak_shard_payload_upper_bytes"], BF16_BYTES)
        self.assertIn("need_independent_auxiliary_review", result["blockers"])
        self.assertFalse(list(self.root.glob("*.safetensors")))

    def test_count_preserving_rename_cannot_pass_text_or_auxiliary_branches(self):
        for name in (
            "model.language_model.layers.3.self_attn.k_proj.weight",
            "mtp.fc.weight",
            "model.visual.patch_embed.proj.weight",
        ):
            with self.subTest(key=name):
                index = self.index()
                mapping = index["weight_map"]
                mapping["unknown"] = mapping.pop(name)
                result = self.report(index)
                self.assertEqual(result["status"], "index_mismatch")
                self.assertEqual(result["index"]["missing_examples"], [name])
                self.assertEqual(result["index"]["unexpected"], 1)
                self.assertIsNone(result["index"]["peak_shard_payload_upper_bytes"])

    def test_size_must_allow_only_whole_optional_fp32_vectors(self):
        index = self.index()
        for extra in (96, 9216, 2, 9312):
            index["metadata"]["total_size"] = BF16_BYTES + extra
            result = self.report(index)
            self.assertEqual(result["status"] == "index_keys_match", extra in (96, 9216))

    def test_exact_decimal_total_size_preserves_raw_identity(self):
        # A Python float would silently erase the fractional byte here.
        original = json.dumps(self.index())
        self.assertEqual(float("55562855904.00000000001"), BF16_BYTES)
        for token in ("55562855904.0", "55562855904.000", "5.5562855904e10", "55562856000.0"):
            raw = original.replace(str(BF16_BYTES), token).encode()
            self.idx.write_bytes(raw)
            result = layout.inspect(self.root)
            self.assertEqual(result["status"], "index_keys_match")
            self.assertEqual(result["index"]["sha256"], hashlib.sha256(raw).hexdigest())
        for token in (
            "55562855904.00000000001",
            "55562855904.5",
            "55562855905.0",
            "-55562855904.0",
            "true",
            "null",
            '"55562855904.0"',
            "NaN",
            "Infinity",
            "1e100000",
            "1e-100000",
        ):
            with self.subTest(token=token):
                self.idx.write_bytes(original.replace(str(BF16_BYTES), token).encode())
                self.assertEqual(layout.inspect(self.root)["status"], "index_mismatch")

    def test_full_scan_accepts_only_exact_byte_counts_and_strict_offsets(self):
        header = b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
        shard = self.root / "model.safetensors"

        def write_tensor(raw):
            shard.write_bytes(len(raw).to_bytes(8, "little") + raw + b"abcd")

        def write_index(token):
            self.idx.write_bytes(
                b'{"weight_map":{"a":"model.safetensors"},"metadata":{"total_size":'
                + token.encode()
                + b"}}"
            )

        write_tensor(header)
        hashes = set()
        for token in ("4", "4.0", "40e-1"):
            write_index(token)
            result = layout.files.inspect_weights(self.root)
            self.assertEqual(result["total_bytes"], 4)
            hashes.add(result["index_sha256"])
        self.assertEqual(len(hashes), 3)
        for token in (
            "false",
            "-4",
            "4.1",
            "4.00000000000000001",
            "5.0",
            "1e99999",
            "1e-99999",
            str(sys.maxsize + 1),
            str(sys.maxsize + 1) + ".0",
            "4.0," + '"total_size":4.0',
        ):
            write_index(token)
            with self.subTest(token=token), self.assertRaises(ValueError):
                layout.files.inspect_weights(self.root)
        write_index("4.0")
        write_tensor(header.replace(b"[0,4]", b"[0,4.0]"))
        with self.assertRaisesRegex(ValueError, "offsets"):
            layout.files.inspect_weights(self.root)

    def test_invalid_or_ambiguous_metadata_must_not_degrade_to_config_only(self):
        index = self.index()
        for shard in ("../other.safetensors", "model-00003-of-00004.safetensors"):
            index["weight_map"]["mtp.fc.weight"] = shard
            self.assertEqual(self.report(index)["status"], "index_mismatch")
        self.idx.write_text('{"weight_map":{},"weight_map":{}}')
        self.assertEqual(layout.inspect(self.root)["status"], "index_mismatch")

    def test_unrelated_or_unsupported_layout(self):
        for changes in (
            dict(model_type="qwen3"),
            dict(language_model_only=True),
            dict(dtype="float16"),
        ):
            self.cfg.write_text(json.dumps(dict(fixture(), **changes)))
            result = layout.inspect(self.root)
            self.assertEqual(result["status"], "unsupported")
            self.assertNotIn("estimated_parameters", result)
