"""Unprefixed vision layout checks and a local Qwen3-VL CPU reference."""

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_vision_layout as vision


def fixture(**overrides):
    base = dict(
        depth=2,
        hidden_size=16,
        intermediate_size=32,
        num_heads=2,
        in_channels=3,
        patch_size=2,
        temporal_patch_size=2,
        spatial_merge_size=2,
        out_hidden_size=24,
        num_position_embeddings=16,
        deepstack_visual_indexes=[0],
    )
    return dict(base, **overrides)


class VisionLayout(unittest.TestCase):
    def test_patch_and_merge_storage_with_and_without_deepstack(self):
        config = fixture(
            depth=4,
            hidden_size=20,
            num_heads=5,
            patch_size=3,
            intermediate_size=41,
            temporal_patch_size=1,
            deepstack_visual_indexes=[1, 3],
        )
        shapes = vision.expected(config, 24)
        self.assertEqual(len(shapes), 9 + 12 * 4 + 6 * 2)
        self.assertEqual(shapes["patch_embed.proj.weight"], [20, 3, 1, 3, 3])
        self.assertEqual(shapes["patch_embed.proj.bias"], [20])
        self.assertEqual(shapes["pos_embed.weight"], [16, 20])
        self.assertEqual(shapes["blocks.3.attn.qkv.weight"], [60, 20])
        self.assertEqual(shapes["blocks.1.attn.qkv.bias"], [60])
        self.assertEqual(shapes["blocks.0.mlp.linear_fc1.weight"], [41, 20])
        self.assertEqual(shapes["blocks.2.mlp.linear_fc2.weight"], [20, 41])
        self.assertEqual(shapes["merger.norm.bias"], [20])
        self.assertEqual(shapes["merger.linear_fc1.weight"], [80, 80])
        self.assertEqual(shapes["merger.linear_fc2.weight"], [24, 80])
        self.assertEqual(shapes["deepstack_merger_list.0.norm.weight"], [80])
        self.assertEqual(shapes["deepstack_merger_list.1.linear_fc2.bias"], [24])
        self.assertNotIn("deepstack_merger_list.3.norm.weight", shapes)
        simple = vision.expected(dict(config, deepstack_visual_indexes=[]), 24)
        self.assertEqual(simple, {k: v for k, v in shapes.items() if not k.startswith("deepstack")})

    def test_explicit_dimensions_only(self):
        for key in fixture():
            case = fixture()
            case.pop(key)
            with self.subTest(missing=key), self.assertRaises(ValueError):
                vision.expected(case, 24)
            for value in (True, -1, 0, None, "4", 2.0):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    vision.expected(dict(case, **{key: value}), 24)
        for dim in (True, 24.0, 23):
            with self.assertRaises(ValueError):
                vision.expected(fixture(), dim)
        with self.assertRaises(ValueError):
            vision.expected([], 24)

    def test_reject_ambiguous_or_unbounded_layout(self):
        for change in (
            dict(num_heads=3),
            dict(num_heads=8),
            dict(num_position_embeddings=15),
            dict(depth=vision.MAX_DEPTH + 1),
            dict(depth=1 << 60),
            dict(patch_size=1 << 30),
            dict(spatial_merge_size=1 << 22),
            dict(out_hidden_size=31),
            dict(merge_size=4),
            dict(num_attention_heads=1),
            dict(num_hidden_layers=1),
            dict(head_dim=4),
            dict(attention_bias=False),
            dict(mlp_bias=1),
            dict(qkv_bias=False),
            dict(use_postshuffle_norm=True),
            dict(quantization_config={}),
            dict(auto_map={"AutoModel": "custom"}),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                vision.expected(fixture(**change), 24)
        for selected in ([1, 0], [0, 0], [True], [-1], [2], [0.0], ["1"], [[]], (1,)):
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                vision.expected(fixture(deepstack_visual_indexes=selected), 24)

    def test_local_qwen3_vl_state_and_forward(self):
        try:
            package = importlib.metadata.distribution("transformers")
            importlib.metadata.version("torch")
        except importlib.metadata.PackageNotFoundError:
            self.skipTest("local Transformers and CPU PyTorch required")
        if package.version != "4.57.6":
            self.skipTest("the reference is Transformers 4.57.6")
        source = package.locate_file("transformers/models/qwen3_vl")
        for file, target in (
            ("modeling_qwen3_vl.py", vision.MODEL_SHA256),
            ("configuration_qwen3_vl.py", vision.CONFIG_SHA256),
        ):
            self.assertEqual(hashlib.sha256((source / file).read_bytes()).hexdigest(), target)
        with patch.dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            TORCH_DEVICE_BACKEND_AUTOLOAD="0",
            USE_TF="0",
            USE_FLAX="0",
        ):
            import torch
            from torch.nn import functional as f
            from transformers.models.qwen3_vl import configuration_qwen3_vl as cfg
            from transformers.models.qwen3_vl import modeling_qwen3_vl as modeling

            for module in (cfg, modeling):
                self.assertEqual(Path(module.__file__).resolve().parent, source.resolve())
            self.addCleanup(torch.set_rng_state, torch.get_rng_state())
            self.addCleanup(torch.set_num_threads, torch.get_num_threads())
            torch.set_num_threads(1)
            torch.default_generator.manual_seed(7)
            with torch.device("cpu"), torch.inference_mode():
                config = cfg.Qwen3VLVisionConfig(**fixture(), attn_implementation="eager")
                model = modeling.Qwen3VLVisionModel(config).eval()
                state = model.state_dict()
                shapes = {k: list(v.shape) for k, v in state.items()}
                self.assertEqual(shapes, vision.expected(config.to_dict(), 24))
                self.assertEqual(sum(v.numel() for v in state.values()), 16704)
                self.assertEqual(
                    hashlib.sha256(
                        json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()
                    ).hexdigest(),
                    "20d9332393b7df3449de0cdc8c7108e47f92cb249aba7017da974744635800e8",
                )
                x = torch.randn(16, 24)
                grid = torch.tensor([[1, 4, 4]], dtype=torch.long)
                seen = []
                handles = [
                    obj.register_forward_hook(lambda m, args, result: seen.append(result.clone()))
                    for obj in (model.patch_embed, *model.blocks)
                ]
                try:
                    output, deep = model(x, grid)
                finally:
                    for handle in handles:
                        handle.remove()
                self.assertEqual([list(t.shape) for t in (output, *deep)], [[4, 24], [4, 24]])
                self.assertTrue(all(torch.isfinite(t).all().item() for t in (output, *deep)))
                # Each input row is one flattened patch. Check the Conv3d axis order
                # against a direct projection, without invoking the patch module.
                flat = state["patch_embed.proj.weight"].flatten(1)
                torch.testing.assert_close(
                    seen[0], f.linear(x, flat, state["patch_embed.proj.bias"])
                )

                def reference(y, name, width):
                    def affine(z, role):
                        key = name + "." + role
                        return f.linear(z, state[key + ".weight"], state[key + ".bias"])

                    z = f.layer_norm(
                        y.reshape(-1, width),
                        (width,),
                        state[name + ".norm.weight"],
                        state[name + ".norm.bias"],
                        1e-6,
                    )
                    return affine(f.gelu(affine(z.reshape(-1, 64), "linear_fc1")), "linear_fc2")

                torch.testing.assert_close(output, reference(seen[2], "merger", 16))
                torch.testing.assert_close(
                    deep[0], reference(seen[1], "deepstack_merger_list.0", 64)
                )
