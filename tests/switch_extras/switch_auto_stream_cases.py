"""Exercise the local CPU reader against an independent dense Qwen3Next reference."""

import importlib.metadata
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import switch_rewrite_tokenizer_cases as tiny

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_checkpoint as checkpoint
    import switch_auto_stream as stream


def _reference(seed, vocab_size=259):
    import torch
    from transformers.models.qwen3_next.modeling_qwen3_next import (
        Qwen3NextConfig,
        Qwen3NextForCausalLM,
    )

    cfg = Qwen3NextConfig(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=4096,
        attn_implementation="eager",
        linear_num_key_heads=2,
        linear_num_value_heads=6,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        mlp_only_layers=list(range(4)),
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        rope_theta=10000000.0,
        partial_rotary_factor=0.5,
    )
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        return Qwen3NextForCausalLM(cfg).eval()


def _split(model):
    """Repack only GDN input projections and the wrapper prefix, preserving learned math."""
    import torch

    result = {}
    for key, w in model.state_dict().items():
        name = key.replace("model.", "model.language_model.", 1)
        if name.endswith("in_proj_qkvz.weight"):
            q, k, v, z = w.view(2, -1, 64).split([8, 8, 24, 24], dim=1)
            result[name.replace("qkvz", "qkv")] = torch.cat([x.flatten(0, 1) for x in (q, k, v)])
            result[name.replace("qkvz", "z")] = z.flatten(0, 1)
        elif name.endswith("in_proj_ba.weight"):
            for role, part in zip("ba", w.view(2, -1, 64).chunk(2, dim=1)):
                result[name.replace("ba.weight", role + ".weight")] = part.flatten(0, 1)
        else:
            result[name] = w
    return result


def make_bundle(root, *, seed=719, dtype="float32", vocab_size=259):
    """Two genuine safetensors shards of a seeded toy decoder, no production weights."""
    from safetensors.torch import save_file

    root = tiny.make_bundle(root)
    model = _reference(seed, vocab_size)
    cfg = model.config
    text = {
        k: getattr(cfg, k)
        for k in (
            "hidden_size",
            "intermediate_size",
            "vocab_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "layer_types",
            "num_hidden_layers",
            "linear_num_key_heads",
            "linear_num_value_heads",
            "linear_key_head_dim",
            "linear_value_head_dim",
            "linear_conv_kernel_dim",
            "rms_norm_eps",
            "max_position_embeddings",
            "hidden_act",
            "partial_rotary_factor",
        )
    }
    text.update(
        model_type="qwen3_5_text",
        dtype=dtype,
        attention_bias=False,
        attn_output_gate=True,
        output_gate_type="swish",
        mamba_ssm_dtype="float32",
        tie_word_embeddings=False,
        full_attention_interval=4,
        eos_token_id=257,
        bos_token_id=258,
        pad_token_id=258,
        rope_parameters=dict(
            rope_type="default",
            rope_theta=cfg.rope_theta,
            partial_rotary_factor=0.5,
            mrope_section=[1, 1, 2],
            mrope_interleaved=True,
        ),
    )
    tiny._write(
        root / "config.json",
        dict(
            model_type="qwen3_5",
            text_config=text,
            language_model_only=True,
            architectures=["Qwen3_5ForConditionalGeneration"],
        ),
    )
    tiny._write(
        root / "generation_config.json", dict(eos_token_id=257, bos_token_id=258, pad_token_id=258)
    )
    state = _split(model.bfloat16() if dtype == "bfloat16" else model)
    index = {}
    for i in range(2):
        name = f"model-0000{i + 1}-of-00002.safetensors"
        part = {k: state[k].contiguous() for k in sorted(state)[i::2]}
        save_file(part, str(root / name))
        index.update(dict.fromkeys(part, name))
    tiny._write(root / "model.safetensors.index.json", dict(weight_map=index))
    return checkpoint.inventory(root)


class Stream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        env = patch.dict(
            os.environ,
            TORCH_DEVICE_BACKEND_AUTOLOAD="0",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_OFFLINE="1",
        )
        env.start()
        cls.addClassCleanup(env.stop)
        try:
            if importlib.metadata.version("transformers") != "4.57.6":
                raise unittest.SkipTest("requires the local Qwen3Next reference")
            import torch
        except (importlib.metadata.PackageNotFoundError, ModuleNotFoundError):
            raise unittest.SkipTest("missing local model dependencies")
        if torch.__version__ != "2.8.0+cpu":
            raise unittest.SkipTest("tested CPU reference requires torch 2.8.0+cpu")
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def compare(self, model, reference, ids):
        import torch

        with torch.inference_mode():
            native = reference(input_ids=torch.tensor(ids, device="cpu"), use_cache=False).logits[
                :, -1
            ]
        for optimized in (False, True):
            observed = model.forward(ids, optimized=optimized)
            self.assertEqual(observed.device.type, "cpu")
            self.assertEqual(observed.dtype, torch.float32)
            self.assertEqual(
                model.last_projection_rows, len(ids) * (1 if optimized else len(ids[0]))
            )
            self.assertEqual(
                set(model.last_profile_ns),
                {"embedding", "linear_attention", "full_attention", "mlp", "final_norm", "lm_head"},
            )
            self.assertTrue(all(type(v) is int and v >= 0 for v in model.last_profile_ns.values()))
            torch.testing.assert_close(observed, native, rtol=0, atol=1e-5)
            self.assertTrue(torch.equal(observed.argmax(-1), native.argmax(-1)))

    def test_text_math_matches_independent_native_model(self):
        manifest = make_bundle(self.root)
        (self.root / "modeling.py").write_text("raise AssertionError()")
        model = stream.Model(self.root, manifest)
        reference = _reference(719)
        self.compare(model, reference, [[1]])
        self.compare(model, reference, [[256, 73, 4, 0, 9, 257, 17], [25, 71, 23, 9, 23, 72, 37]])
        self.assertEqual(checkpoint.inventory(self.root), manifest)

    def test_bf16_above_old_parameter_limit_and_bounded_matrix_rows(self):
        # A padded output vocabulary is common. Token ids exercised here are in the tokenizer.
        manifest = make_bundle(self.root, dtype="bfloat16", vocab_size=40000)
        self.assertGreater(manifest["parameter_count"], 5_000_000)
        self.assertEqual(manifest["shards"], 2)
        model = stream.Model(self.root, manifest)
        with patch.object(stream, "BLOCK_BYTES", 1 << 20):
            self.compare(model, _reference(719, 40000).bfloat16().float(), [[8, 7, 9, 4, 3]])
            self.assertEqual(model.last_weight_chunk_bytes, 1 << 20)

    def test_incompatible_inputs_and_runtime(self):
        import torch

        model = stream.Model(self.root, make_bundle(self.root))
        for ids in (
            [],
            [[]],
            [[0], [2, 3]],
            [[258]],
            [[259]],
            [[True]],
            [[-1]],
            [[0]] * 17,
            [[0] * 513],
            [[1] * 512] * 3,
        ):
            with self.assertRaises(ValueError):
                model.forward(ids)
        with torch.autocast(device_type="cpu"), self.assertRaises(ValueError):
            model.forward([[1]])
        with self.assertRaises(ValueError):
            model.forward([[1]], optimized=1)

    def test_stale_manifest_and_later_weight_substitution(self):
        manifest = make_bundle(self.root)
        model = stream.Model(self.root, manifest)
        name = next(self.root.glob("*.safetensors"))
        raw = name.read_bytes()
        name.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        os.utime(name, ns=(1_600_000_000_000_000_000,) * 2)
        with self.assertRaisesRegex(ValueError, "inventory drift"):
            stream.Model(self.root, manifest)
        with self.assertRaisesRegex(ValueError, "changed"):
            model.forward([[7]])

    def test_fresh_inventory_does_not_authorize_unsupported_math(self):
        make_bundle(self.root)
        path = self.root / "config.json"
        original = json.loads(path.read_bytes())
        for change in (
            dict(hidden_act="relu"),
            dict(output_gate_type="identity"),
            dict(partial_rotary_factor=0.25),
            dict(rope_scaling={"factor": 2}),
            dict(use_sliding_window=True),
            dict(rms_norm_eps=False),
        ):
            tiny._write(path, dict(original, text_config=dict(original["text_config"], **change)))
            manifest = checkpoint.inventory(self.root)
            with self.assertRaises(ValueError):
                stream.Model(self.root, manifest)
