"""Grid arithmetic, workspace assumptions and a local vision-only CPU reference."""

from copy import deepcopy
import hashlib
import importlib.metadata
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_visual_tokens as visual


def fixture():
    v = dict(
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
    text = dict(input_tokens=32, output_tokens=4, batch=2, weight=0.5)
    mixed = dict(
        text,
        vision=dict(
            text_tokens=16,
            items=[
                dict(kind="image", grid_thw=[1, 4, 4], tokens=4),
                dict(kind="video", grid_thw=[2, 4, 6], tokens=12),
            ],
        ),
    )
    return dict(
        model=dict(dtype="FP32", structure=dict(hidden_size=24), vision_config=v),
        workloads=[text, mixed],
    )


def with_vision(case, row=0):
    """Augment a text planning fixture without changing its prompt lengths or batch sizes.

    The tiny synthetic tower and grids do not represent the checkpoint named by the base case.
    """
    result = deepcopy(case)
    sample = fixture()
    model = result["model"]
    model["vision_config"] = dict(
        sample["model"]["vision_config"], out_hidden_size=model["structure"]["hidden_size"]
    )
    workload = result["workloads"][row]
    declaration = sample["workloads"][1]["vision"]
    declaration["text_tokens"] = workload["input_tokens"] - sum(
        item["tokens"] for item in declaration["items"]
    )
    if declaration["text_tokens"] < 1:
        raise ValueError("fixture requires at least 17 input positions")
    workload["vision"] = declaration
    return result


class VisualTokens(unittest.TestCase):
    def setUp(self):
        self.case = fixture()
        self.v = self.case["model"]["vision_config"]
        self.row = self.case["workloads"][1]

    def test_text_rows_preserve_alignment_and_do_not_create_visual_cost(self):
        case = deepcopy(self.case)
        case["workloads"].pop()
        self.assertIsNone(visual.inspect(case))
        case["model"].pop("vision_config")
        self.assertIsNone(visual.inspect(case))
        original = deepcopy(self.case)
        text, mixed = visual.inspect(self.case)
        self.assertIsNone(text)
        self.assertEqual(self.case, original)
        self.assertEqual([x["tokens"] for x in mixed["items"]], [4, 12])
        self.assertEqual((mixed["visual_tokens"], mixed["patches"], mixed["frames"]), (16, 64, 3))
        self.assertEqual(mixed["text_tokens"] + mixed["visual_tokens"], self.row["input_tokens"])

    def test_planner_fixture_preserves_shape_and_base_case(self):
        case = dict(
            model=dict(dtype="BF16", structure=dict(hidden_size=5120)),
            workloads=[dict(input_tokens=4096, batch=1), dict(input_tokens=8192, batch=32)],
        )
        original = deepcopy(case)
        converted = with_vision(case, row=1)
        text, mixed = visual.inspect(converted)
        self.assertEqual(case, original)
        self.assertIsNone(text)
        self.assertEqual(mixed["text_tokens"], 8192 - 16)
        self.assertEqual(mixed["workspace_parts"]["deepstack"], 16 * 5120 * 2)
        self.assertEqual(mixed["batch_workspace_bytes"], mixed["workspace_bytes"] * 32)

    def test_workspace_uses_per_frame_attention_and_retained_features(self):
        result = visual.inspect(self.case)[1]
        self.assertEqual(
            result["workspace_stage_bytes"], dict(attention=38400, mlp=20480, merger=8192)
        )
        self.assertEqual(
            result["workspace_parts"],
            dict(
                packed_pixels=6144,
                patch_embeddings=4096,
                rotary=4096,
                visual_embeddings=1536,
                deepstack=1536,
                peak_stage=38400,
            ),
        )
        self.assertEqual(result["workspace_bytes"], 55808)
        self.assertEqual(result["batch_workspace_bytes"], 2 * 55808)
        self.case["baseline"] = dict(tp=8, dp=4, pp=2)
        self.assertEqual(visual.inspect(self.case)[1], result)
        self.v["deepstack_visual_indexes"] = []
        self.assertEqual(visual.inspect(self.case)[1]["workspace_bytes"], 55808 - 1536)
        self.case["model"]["dtype"] = "BF16"
        half = visual.inspect(self.case)[1]
        self.assertEqual(half["workspace_parts"]["packed_pixels"], 6144)
        self.assertEqual(
            half["workspace_stage_bytes"]["attention"], 6 * 64 * 16 * 2 + 8 * 2 * 24**2
        )
        self.v["intermediate_size"] = 512
        mlp = visual.inspect(self.case)[1]
        self.assertEqual(mlp["workspace_parts"]["peak_stage"], 64 * (16 + 1024) * 2)

    def test_same_total_token_count_does_not_make_workspaces_equivalent(self):
        # 48 patches in two independent video slices versus one merged spatial view.
        original = visual.inspect(self.case)[1]
        self.row["vision"]["items"][1]["grid_thw"] = [1, 8, 6]
        changed = visual.inspect(self.case)[1]
        self.assertEqual(changed["visual_tokens"], original["visual_tokens"])
        self.assertEqual(changed["patches"], original["patches"])
        self.assertEqual(changed["frames"], 2)
        self.assertGreater(changed["workspace_bytes"], original["workspace_bytes"])

    def test_axis_divisibility_and_per_item_evidence(self):
        self.assertEqual(visual.item_tokens(self.v, "video", [2, 4, 6]), 12)
        self.assertEqual(visual.item_tokens(self.v, "image", [1, 2, 2]), 1)
        for kind, grid in (
            ("image", [2, 4, 4]),
            ("audio", [1, 4, 4]),
            ("video", [2, 3, 4]),
            ("video", [2, 4, 3]),
            ("video", [0, 2, 2]),
            ("video", [1, -2, 2]),
            ("image", [True, 4, 4]),
            ("image", [1, 4.0, 4]),
            ("image", [1, 4, "4"]),
            ("video", [2, 4]),
            ("image", (1, 4, 4)),
            ("video", [1, 65536, 65536]),
        ):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                visual.item_tokens(self.v, kind, grid)
        # A total-only validator would pass these swapped counts.
        image, video = self.row["vision"]["items"]
        image["tokens"], video["tokens"] = video["tokens"], image["tokens"]
        with self.assertRaisesRegex(ValueError, "item token"):
            visual.inspect(self.case)

    def test_reject_partial_or_invalid_declarations(self):
        for change in (
            lambda c: c["model"].pop("vision_config"),
            lambda c: c["model"].update(dtype="int8"),
            lambda c: c["model"]["structure"].update(hidden_size=25),
            lambda c: c["model"]["vision_config"].update(spatial_merge_size=False),
            lambda c: c["workloads"][1].update(vision=None),
            lambda c: c["workloads"][1].update(input_tokens=16),
            lambda c: c["workloads"][1].update(batch=1 << 30),
            lambda c: c["workloads"][1]["vision"].update(items=[]),
            lambda c: c["workloads"][1]["vision"].update(extra=1),
            lambda c: c["workloads"][1]["vision"].update(text_tokens=True),
            lambda c: c["workloads"][1]["vision"].pop("text_tokens"),
            lambda c: c["workloads"][1]["vision"]["items"][0].update(tokens=4.0),
            lambda c: c["workloads"][1]["vision"]["items"][0].update(other=0),
            lambda c: c["workloads"][1]["vision"]["items"][0].pop("grid_thw"),
        ):
            case = deepcopy(self.case)
            change(case)
            with self.assertRaises(ValueError):
                visual.inspect(case)
        self.row["vision"]["items"] *= 129
        self.row["input_tokens"] = 16 * 130
        with self.assertRaisesRegex(ValueError, "items"):
            visual.inspect(self.case)
        self.row["vision"]["items"] = [
            dict(kind="image", grid_thw=[1, 32768, 32768], tokens=1 << 28)
        ]
        self.row.update(batch=1, input_tokens=16 + (1 << 28))
        with self.assertRaisesRegex(ValueError, "workspace"):
            visual.inspect(self.case)

    def test_installed_vision_model_produces_predicted_rows_for_image_and_video(self):
        try:
            package = importlib.metadata.distribution("transformers")
            importlib.metadata.version("torch")
        except importlib.metadata.PackageNotFoundError:
            self.skipTest("local CPU PyTorch and Transformers required")
        if package.version != "4.57.6":
            self.skipTest("reference pinned to Transformers 4.57.6")
        source = package.locate_file("transformers/models/qwen3_vl")
        for file, target in (
            ("modeling_qwen3_vl.py", visual.layout.MODEL_SHA256),
            ("configuration_qwen3_vl.py", visual.layout.CONFIG_SHA256),
        ):
            self.assertEqual(hashlib.sha256((source / file).read_bytes()).hexdigest(), target)
        with patch.dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TORCH_DEVICE_BACKEND_AUTOLOAD="0",
            HF_HUB_DISABLE_TELEMETRY="1",
            USE_TF="0",
            USE_FLAX="0",
        ):
            import torch
            from transformers.models.qwen3_vl import configuration_qwen3_vl as cfg
            from transformers.models.qwen3_vl import modeling_qwen3_vl as modeling

            for module in (cfg, modeling):
                self.assertEqual(Path(module.__file__).resolve().parent, source.resolve())
            self.addCleanup(torch.set_rng_state, torch.get_rng_state())
            self.addCleanup(torch.set_num_threads, torch.get_num_threads())
            torch.set_num_threads(1)
            torch.default_generator.manual_seed(7)
            with torch.device("cpu"), torch.inference_mode():
                config = cfg.Qwen3VLVisionConfig(**self.v, attn_implementation="eager")
                model = modeling.Qwen3VLVisionModel(config).eval()
                row = visual.inspect(self.case)[1]
                patches = [torch.randn(n, 24) for n in (16, 48)]
                grids = [
                    torch.tensor([item["grid_thw"]], dtype=torch.long) for item in row["items"]
                ]
                separate = []
                for x, grid, item in zip(patches, grids, row["items"]):
                    output, deep = model(x, grid)
                    self.assertEqual(len(deep), 1)
                    for features in (output, *deep):
                        self.assertEqual(list(features.shape), [item["tokens"], 24])
                        self.assertTrue(torch.isfinite(features).all().item())
                    separate.append((output, deep[0]))
                together, deep = model(torch.cat(patches), torch.cat(grids))
                for i, features in enumerate((together, *deep)):
                    self.assertEqual(list(features.shape), [row["visual_tokens"], 24])
                    torch.testing.assert_close(features, torch.cat([pair[i] for pair in separate]))
