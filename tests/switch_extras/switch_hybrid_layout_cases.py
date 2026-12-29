"""Binary layout counterexamples, plus an optional real local Qwen3Next state dict."""

import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
try:
    from switch_checkpoint import inventory
finally:
    sys.path.pop(0)


def _json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _fixture(next_model=False):
    text = dict(
        model_type="qwen3_next" if next_model else "qwen3_5_text",
        vocab_size=8,
        max_position_embeddings=128,
        hidden_size=16,
        intermediate_size=24,
        dtype="bfloat16",
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        layer_types=["linear_attention", "full_attention"],
        linear_conv_kernel_dim=3,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=3,
        linear_value_head_dim=5,
    )
    if next_model:
        text.update(
            num_experts=3,
            num_experts_per_tok=2,
            moe_intermediate_size=7,
            shared_expert_intermediate_size=9,
            decoder_sparse_step=2,
            mlp_only_layers=[],
        )
    else:
        text["attn_output_gate"] = True
    shapes = {"embed_tokens.weight": [8, 16], "norm.weight": [16]}
    for i in (0, 1):
        shapes[f"layers.{i}.input_layernorm.weight"] = [16]
        shapes[f"layers.{i}.post_attention_layernorm.weight"] = [16]
    for k, v in {
        "conv1d.weight": [32, 1, 3],
        "dt_bias": [4],
        "A_log": [4],
        "norm.weight": [5],
        "out_proj.weight": [16, 20],
        **(
            {"in_proj_qkvz.weight": [52, 16], "in_proj_ba.weight": [8, 16]}
            if next_model
            else {
                "in_proj_qkv.weight": [32, 16],
                "in_proj_z.weight": [20, 16],
                "in_proj_b.weight": [4, 16],
                "in_proj_a.weight": [4, 16],
            }
        ),
    }.items():
        shapes["layers.0.linear_attn." + k] = v
    for k, v in {
        "q_proj": [32, 16],
        "k_proj": [8, 16],
        "v_proj": [8, 16],
        "o_proj": [16, 16],
        "q_norm": [8],
        "k_norm": [8],
    }.items():
        shapes["layers.1.self_attn." + k + ".weight"] = v

    def mlp(prefix, width):
        shapes[prefix + "gate_proj.weight"] = [width, 16]
        shapes[prefix + "up_proj.weight"] = [width, 16]
        shapes[prefix + "down_proj.weight"] = [16, width]

    mlp("layers.0.mlp.", 24)
    if next_model:
        shapes["layers.1.mlp.gate.weight"] = [3, 16]
        shapes["layers.1.mlp.shared_expert_gate.weight"] = [1, 16]
        for i in range(3):
            mlp(f"layers.1.mlp.experts.{i}.", 7)
        mlp("layers.1.mlp.shared_expert.", 9)
    else:
        mlp("layers.1.mlp.", 24)
    return text, {"model." + k: v for k, v in shapes.items()} | {"lm_head.weight": [8, 16]}


class HybridLayout(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        _json(self.root / "tokenizer.json", dict(model=dict(vocab={"end": 0})))
        _json(self.root / "tokenizer_config.json", dict(eos_token="end"))

    def inspect(self, config, shapes, overrides=None):
        _json(self.root / "config.json", config)
        header = {}
        n = 0
        for name, shape in shapes.items():
            dtype = (overrides or {}).get(name, "BF16")
            end = n + math.prod(shape) * {"BF16": 2, "F16": 2, "F32": 4}[dtype]
            header[name] = dict(shape=shape, dtype=dtype, data_offsets=[n, end])
            n = end
        raw = json.dumps(header).encode()
        raw += b" " * (-len(raw) % 8)
        (self.root / "model.safetensors").write_bytes(
            len(raw).to_bytes(8, "little") + raw + bytes(n)
        )
        return inventory(self.root)

    def test_split_gdn_cannot_omit_or_resize_recurrent_and_gate_weights(self):
        config, shapes = _fixture()
        for field in (
            "conv1d.weight",
            "A_log",
            "dt_bias",
            "norm.weight",
            "in_proj_a.weight",
            "in_proj_b.weight",
        ):
            key = "model.layers.0.linear_attn." + field
            missing = shapes.copy()
            missing.pop(key)
            for bad in (missing, dict(shapes, **{key: [1]})):
                with self.subTest(field=key), self.assertRaisesRegex(ValueError, key):
                    self.inspect(config, bad)

    def test_split_gdn_text_and_multimodal_auxiliaries(self):
        text, shapes = _fixture()
        report = self.inspect(text, shapes, {"model.layers.0.linear_attn.A_log": "F32"})
        self.assertEqual(report["text_tensors_checked"], len(shapes))
        self.assertEqual(report["unverified_layout_tensors"], 0)
        nested = {k.replace("model.", "model.language_model."): v for k, v in shapes.items()}
        nested["model.visual.patch_embed.proj.weight"] = [7]
        nested["mtp.layers.0.input_layernorm.weight"] = [2]
        wrapper = dict(
            model_type="qwen3_5", text_config=dict(text, mtp_num_hidden_layers=1), vision_config={}
        )
        report = self.inspect(wrapper, nested)
        self.assertEqual(report["text_tensors_checked"], len(shapes))
        self.assertEqual(report["unverified_layout_tensors"], 2)

    def test_next_routing_experts_gated_attention_and_bias(self):
        config, shapes = _fixture(True)
        self.assertEqual(self.inspect(config, shapes)["unverified_layout_tensors"], 0)
        config["decoder_sparse_step"] = 1
        config["mlp_only_layers"] = [0]
        report = self.inspect(config, shapes)
        self.assertEqual(report["unverified_layout_tensors"], 0)
        for name in shapes:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                self.inspect(config, {**shapes, name: [1]})
        config["attention_bias"] = True
        with self.assertRaisesRegex(ValueError, "bias"):
            self.inspect(config, shapes)
        for field, size in (("q", 32), ("k", 8), ("v", 8), ("o", 16)):
            shapes["model.layers.1.self_attn." + field + "_proj.bias"] = [size]
        self.assertEqual(self.inspect(config, shapes)["unverified_layout_tensors"], 0)

    def test_tied_output_is_counted_once_and_alias_is_not_a_stored_tensor(self):
        config, shapes = _fixture(True)
        config["tie_word_embeddings"] = True
        both = self.inspect(config, shapes)
        shapes.pop("lm_head.weight")
        one = self.inspect(config, shapes)
        self.assertEqual(one["unverified_layout_tensors"], 0)
        self.assertEqual(one["text_tensors_checked"], one["tensors"])
        self.assertEqual(one["weights_sha256"], both["weights_sha256"])
        self.assertEqual(one["parameter_count"], both["parameter_count"])

    def test_wrapper_cannot_override_text_layout_or_sneak_in_quantization(self):
        text, shapes = _fixture()
        for extra in (
            dict(num_experts=7),
            dict(dtype="float16"),
            dict(load_in_4bit=True),
            dict(quant_method="awq"),
            dict(compression_config={}),
            dict(quantization_config={}),
            dict(attn_output_gate=False),
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.inspect(dict(model_type="qwen3_5", text_config=text, **extra), shapes)

    def test_reject_unsupported_routing_or_layout(self):
        config, shapes = _fixture(True)
        for bad in (
            dict(mlp_only_layers=[True]),
            dict(mlp_only_layers=[0, 0]),
            dict(mlp_only_layers=[2]),
            dict(mlp_only_layers=[1]),
            dict(decoder_sparse_step=0),
            dict(decoder_sparse_step=True),
            dict(num_experts_per_tok=4),
            dict(linear_num_value_heads=3),
            dict(quantization_config={}),
            dict(shared_expert_intermediate_size=0),
            dict(model_type="qwen3_5_moe_text"),
            dict(attn_output_gate=False),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.inspect(dict(config, **bad), shapes)
        for extra in (
            "mlp.experts.3.up_proj.weight",
            "mlp.experts.gate_up_proj",
            "self_attn.q_proj.qweight",
            "self_attn.q_proj.bias",
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.inspect(config, {**shapes, "model.layers.1." + extra: [2]})
        with self.assertRaisesRegex(ValueError, "dtype"):
            self.inspect(config, shapes, {"model.layers.0.linear_attn.dt_bias": "F16"})

    def test_real_cpu_next_4576(self):
        try:
            version = importlib.metadata.version("transformers")
            for dep in ("torch", "safetensors"):
                importlib.metadata.version(dep)
        except importlib.metadata.PackageNotFoundError:
            self.skipTest("optional local PyTorch, Transformers and Safetensors required")
        if version != "4.57.6":
            self.skipTest("this storage contract targets Transformers 4.57.6")
        with (
            patch.dict(
                os.environ,
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                TORCH_DEVICE_BACKEND_AUTOLOAD="0",
                HF_HUB_DISABLE_TELEMETRY="1",
                USE_TF="0",
                USE_FLAX="0",
            ),
            patch.object(sys, "path", [str(SCRIPTS), *sys.path]),
        ):
            import torch
            from safetensors.torch import save_file
            from transformers.models.qwen3_next.modeling_qwen3_next import (
                FusedRMSNormGated,
                Qwen3NextConfig,
                Qwen3NextForCausalLM,
            )
            from switch_state_capture import weights

            if FusedRMSNormGated is not None:
                self.skipTest("Qwen3Next would initialize a device-specific fused norm")
            cfg = Qwen3NextConfig(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=3,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                max_position_embeddings=128,
                attn_implementation="eager",
                use_cache=True,
                linear_num_key_heads=2,
                linear_num_value_heads=4,
                linear_key_head_dim=8,
                linear_value_head_dim=8,
                linear_conv_kernel_dim=4,
                num_experts=4,
                num_experts_per_tok=2,
                moe_intermediate_size=16,
                shared_expert_intermediate_size=24,
                decoder_sparse_step=1,
                mlp_only_layers=[0],
                layer_types=["linear_attention", "full_attention", "linear_attention"],
            )
            rng = torch.random.default_generator
            self.addCleanup(rng.set_state, rng.get_state())
            rng.manual_seed(729)
            with torch.device("cpu"):
                model = Qwen3NextForCausalLM(cfg).eval()
            _json(self.root / "config.json", dict(cfg.to_dict(), dtype="float32"))
            save_file(model.state_dict(), str(self.root / "model.safetensors"))
            result = inventory(self.root)
            self.assertEqual(result["weights_sha256"], weights(model))
            self.assertEqual(result["parameter_count"], 45136)
            self.assertEqual(result["text_tensors_checked"], 66)
            self.assertEqual(result["unverified_layout_tensors"], 0)


if __name__ == "__main__":
    unittest.main()
