"""Binary storage and admission counterexamples. No device or model download."""

import json
from pathlib import Path
import subprocess
import sys
import unittest

import switch_checkpoint_cases as tiny
import switch_hybrid_layout_cases as hybrid
import switch_transition_cases as transitions

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_checkpoint as ck
    from switch_arch import inspect_config
    from switch_trial import digest
finally:
    sys.path.pop(0)


class AuxiliaryTests(unittest.TestCase):
    def setUp(self):
        self.f = tiny.CheckpointTests()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)

    def bind(self):
        f = self.f
        src, dst = inspect_config(f.src), inspect_config(f.dst)
        f.catalog.update(source_sha256=src["sha256"], target_sha256=dst["sha256"])
        f.catalog["options"]["all"]["covers"] = dst["nodes"]
        f.case["model"].update(
            config_sha256=dst["sha256"], structure=dst["features"], architecture=dst["model_type"]
        )
        return f.bind()

    def test_absence_has_no_unverified_tensors_but_cannot_clear_review(self):
        f = self.f
        for path in (f.src, f.dst):
            conf = json.loads((path / "config.json").read_bytes())
            conf.update(mtp_num_hidden_layers=1, vision_config=dict(depth=2))
            tiny.write(path / "config.json", conf)
        info = self.bind()
        self.assertEqual(info["unverified_layout_tensors"], 0)
        result = f.assess()
        self.assertEqual(result["action"], "review_checkpoint")
        self.assertEqual(
            result["layout_gaps"],
            {s: {"vision": "missing", "mtp": "missing"} for s in ("source", "target")},
        )
        self.assertNotIn("admission_sha256", result)
        self.assertFalse(result["operator_change_authorized"])

    def test_replay_must_notice_changed_processor(self):
        self.bind()
        tiny.write(self.f.dst / "preprocessor_config.json", {"patch_size": 7})
        self.assertEqual(self.f.assess()["action"], "reject")

    def test_no_missing_branch_inference_from_text_layout(self):
        f = hybrid.HybridLayout()
        f.setUp()
        self.addCleanup(f.doCleanups)
        text, shapes = hybrid._fixture()
        config = dict(
            model_type="qwen3_5",
            vision_config=dict(depth=27),
            text_config=dict(text, mtp_num_hidden_layers=1),
        )
        info = f.inspect(config, shapes)
        self.assertEqual(info["unverified_layout_tensors"], 0)
        self.assertEqual(info["auxiliary"]["vision"]["status"], "missing")
        self.assertEqual(info["auxiliary"]["mtp"]["status"], "missing")

    def dual(self):
        f = self.f
        text, base = hybrid._fixture()
        text.update(
            mtp_num_hidden_layers=1,
            mtp_use_dedicated_embeddings=False,
            max_position_embeddings=16384,
        )
        vision = dict(
            depth=1,
            hidden_size=8,
            intermediate_size=12,
            num_heads=2,
            in_channels=3,
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=2,
            out_hidden_size=16,
            num_position_embeddings=16,
            deepstack_visual_indexes=[],
        )
        self.config = dict(
            model_type="qwen3_5",
            text_config=text,
            vision_config=vision,
            image_token_id=1,
            video_token_id=2,
            vision_start_token_id=3,
            vision_end_token_id=4,
        )
        for path in (f.src, f.dst):
            tiny.write(
                path / "tokenizer.json",
                dict(
                    model=dict(
                        vocab={
                            "end": 0,
                            "image": 1,
                            "video": 2,
                            "start": 3,
                            "stop": 4,
                        }
                    )
                ),
            )
            tiny.write(path / "tokenizer_config.json", dict(eos_token="end", image_token="image"))
            for name in ("preprocessor_config.json", "video_preprocessor_config.json"):
                tiny.write(path / name, dict(patch_size=2, temporal_patch_size=2, merge_size=2))
            (path / "model.safetensors.index.json").unlink()

        # Independent binary fixture. Reuse the known full-attention dimensions
        # of layer 1 rather than calling the layout checker to generate a pass.
        self.shapes = {k.replace("model.", "model.language_model."): v for k, v in base.items()}
        self.shapes.update(
            {
                k.replace("model.layers.1.", "mtp.layers.0."): v
                for k, v in base.items()
                if k.startswith("model.layers.1.")
            }
        )
        for k, shape in {
            "pre_fc_norm_embedding": [16],
            "pre_fc_norm_hidden": [16],
            "fc": [16, 32],
            "norm": [16],
        }.items():
            self.shapes["mtp." + k + ".weight"] = shape
        self.shapes["model.visual.pos_embed.weight"] = [16, 8]
        for k, shape in {
            "patch_embed.proj": [8, 3, 2, 2, 2],
            "merger.norm": [8],
            "merger.linear_fc1": [32, 32],
            "merger.linear_fc2": [16, 32],
            "blocks.0.norm1": [8],
            "blocks.0.norm2": [8],
            "blocks.0.attn.qkv": [24, 8],
            "blocks.0.attn.proj": [8, 8],
            "blocks.0.mlp.linear_fc1": [12, 8],
            "blocks.0.mlp.linear_fc2": [8, 12],
        }.items():
            self.shapes["model.visual." + k + ".weight"] = shape
            self.shapes["model.visual." + k + ".bias"] = shape[:1]
        f.case["model"]["dtype"] = "BF16"
        for folder in (f.src, f.dst):
            self.write(folder, self.shapes)
        return self.bind()

    def write(self, folder, shapes, overrides=None):
        writer = hybrid.HybridLayout()
        writer.root = folder
        return writer.inspect(self.config, shapes, overrides)

    def review(self):
        f = self.f
        reviews = {}
        for side, path in (("source", f.src), ("target", f.dst)):
            reviews[side] = {}
            for role, prefix, profile in (
                ("mtp", "mtp.", "shared-dense-full-attention-v1"),
                ("vision", "model.visual.", "qwen3vl-vision-v1"),
            ):
                rows = {
                    k[len(prefix) :]: [v, "BF16"]
                    for k, v in self.shapes.items()
                    if k.startswith(prefix)
                }
                reviews[side][role] = dict(
                    reviewed=True,
                    profile=profile,
                    layout_sha256=digest(rows),
                    manifest_sha256=f.case["checkpoints"][side]["manifest_sha256"],
                    model_source_sha256=digest(["test source", role]),
                    review_sha256=digest(["test review", role, side]),
                )
        f.catalog["auxiliary_layouts"] = reviews
        return reviews

    def test_matched_both_sides_need_independent_review_and_drift_stops(self):
        info = self.dual()
        self.assertEqual(info["unverified_layout_tensors"], 0)
        self.assertEqual(info["text_tensors_checked"], 28)
        self.assertEqual(info["auxiliary_tensors_checked"], 36)
        self.assertEqual(info["tensors"], 64)
        self.assertEqual(
            self.f.assess()["layout_gaps"]["source"]["mtp"], "need_independent_reference"
        )
        reviews = self.review()
        ok = self.f.assess()
        self.assertEqual(ok["action"], "profile_and_tune", ok)
        self.assertTrue(ok["diagnostic_only"])
        self.assertFalse(ok["deployment_permitted"])
        old = reviews["source"].pop("vision")
        self.assertEqual(
            self.f.assess()["layout_gaps"], {"source": {"vision": "need_independent_reference"}}
        )
        reviews["source"]["vision"] = old
        for key in ("layout_sha256", "manifest_sha256", "review_sha256", "model_source_sha256"):
            saved = old[key]
            old[key] = "0" * 64
            self.assertEqual(self.f.assess()["action"], "reject")
            old[key] = saved
        for name in ("preprocessor_config.json", "video_preprocessor_config.json"):
            file = self.f.dst / name
            original = file.read_bytes()
            tiny.write(file, dict(patch_size=2, temporal_patch_size=2, merge_size=2, resize=True))
            self.assertEqual(self.f.assess()["action"], "reject")
            self.bind()
            self.assertEqual(self.f.assess()["action"], "reject")
            self.review()
            self.assertEqual(self.f.assess()["action"], "review_tokenizer")
            file.write_bytes(original)
            self.bind()
            self.review()

    def test_per_branch_storage_gaps_survive_repinning(self):
        self.dual()
        for role, key in (
            ("mtp", "mtp.layers.0.self_attn.q_proj.weight"),
            ("vision", "model.visual.merger.linear_fc2.weight"),
        ):
            shape = self.shapes[key]
            for changes, dtype in ((None, {}), (shape[::-1], {}), (shape, {key: "F16"})):
                shapes = dict(self.shapes)
                if changes is None:
                    shapes.pop(key)
                else:
                    shapes[key] = changes
                self.write(self.f.src, shapes, dtype)
                self.bind()
                self.review()
                result = self.f.assess()
                self.assertEqual(result["action"], "review_checkpoint")
                self.assertEqual(result["layout_gaps"], {"source": {role: "layout_mismatch"}})
        for key, role, reason in (
            ("model.mtp.fc.weight", "mtp", "ambiguous_prefix"),
            ("mtp.layers.1.extra.weight", "mtp", "layout_mismatch"),
            ("model.visual.extra", "vision", "layout_mismatch"),
        ):
            info = self.write(self.f.src, {**self.shapes, key: [1]})
            self.assertEqual(info["auxiliary"][role]["status"], reason)
        self.write(self.f.src, {**self.shapes, "mystery.weight": [1]})
        self.bind()
        self.review()
        self.assertEqual(self.f.assess()["layout_gaps"], {"source": {"unclassified_tensors": 1}})

    def test_geometry_and_tokenizer_cannot_be_substituted(self):
        self.dual()
        for name, changes in (
            ("preprocessor_config.json", {"merge_size": 1}),
            ("video_preprocessor_config.json", {"temporal_patch_size": True}),
            ("tokenizer_config.json", {"image_token": "video"}),
        ):
            path = self.f.dst / name
            original = path.read_bytes()
            tiny.write(path, dict(json.loads(original), **changes))
            self.assertEqual(
                ck.inventory(self.f.dst)["auxiliary"]["vision"]["status"], "input_mismatch"
            )
            path.write_bytes(original)
        for bad in (2, 5, 800):
            config = dict(self.config, image_token_id=bad)
            tiny.write(self.f.dst / "config.json", config)
            self.assertEqual(
                ck.inventory(self.f.dst)["auxiliary"]["vision"]["status"], "input_mismatch"
            )
        tiny.write(self.f.dst / "config.json", self.config)
        (self.f.dst / "video_preprocessor_config.json").unlink()
        self.assertEqual(
            ck.inventory(self.f.dst)["auxiliary"]["vision"]["status"], "input_mismatch"
        )
        tiny.write(self.f.dst / "preprocessor_extra.json", {})
        with self.assertRaisesRegex(ValueError, "sidecar"):
            ck.inventory(self.f.dst)

    def test_unsupported_mtp_or_unannounced_branch(self):
        self.dual()
        text = self.config["text_config"]
        for count, dedicated, status in (
            (0, False, "undeclared"),
            (257, False, "unsupported"),
            (1, True, "unsupported"),
            (2, False, "layout_mismatch"),
        ):
            text.update(mtp_num_hidden_layers=count, mtp_use_dedicated_embeddings=dedicated)
            r = self.write(self.f.dst, self.shapes)
            self.assertEqual(r["auxiliary"]["mtp"]["status"], status)

    def test_baseline_cannot_strip_nested_scope(self):
        trial = transitions.TransitionTests()
        trial.setUp()
        self.addCleanup(trial.doCleanups)
        self.assertEqual(trial.route(trial.record)["action"], "keep_baseline")
        trial.record["cells"][-1]["source"] = "synthetic-trace"
        self.assertEqual(trial.route(trial.record)["action"], "reject")

    def test_explicit_mtp_overrides_and_processor_conflicts(self):
        self.dual()
        f = self.f
        tiny.write(f.dst / "processor_config.json", {"processor_class": "local-test"})
        self.assertEqual(ck.inventory(f.dst)["auxiliary"]["vision"]["status"], "shape_match")
        tiny.write(f.dst / "processor_config.json", {"spatial_merge_size": 4})
        self.assertEqual(ck.inventory(f.dst)["auxiliary"]["vision"]["status"], "input_mismatch")
        for key, value in (
            ("mtp_hidden_size", 32),
            ("mtp_attn_output_gate", 1),
            ("mtp_layer_types", ["linear_attention"]),
        ):
            tiny.write(f.dst / "config.json", {**self.config, key: value})
            self.assertEqual(ck.inventory(f.dst)["auxiliary"]["mtp"]["status"], "unsupported")

    def test_config_projection_has_no_authority_over_weighted_admission(self):
        self.dual()
        f = self.f
        f.catalog.pop("checkpoints_sha256")
        f.case.pop("checkpoints")
        args = f.case, f.src / "config.json", f.dst / "config.json", f.catalog
        route = tiny.assess(*args)
        self.assertEqual(route["identity_scope"], "config_only")
        for side in ("source", "target"):
            metadata = route["auxiliary_requirements"][side]
            self.assertEqual(metadata["mtp"]["expected_tensors"], 15)
            self.assertEqual(metadata["vision"]["expected_tensors"], 21)
            self.assertEqual(metadata["vision"]["status"], "needs_weights")
        self.assertEqual(tiny.assess(*args, baseline={})["action"], "review_checkpoint")

    def test_joint_cli_replays_review_and_rejects_replaced_processor(self):
        self.dual()
        f = self.f
        tiny.write(f.root / "case.json", f.case)
        catalog = f.root / "catalog.json"
        command = [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            "scripts/switch_loop.py",
            "joint",
            "plan",
            f.root / "case.json",
            "--source-config",
            f.src,
            "--target-config",
            f.dst,
            "--implementations",
            catalog,
        ]

        def run(mode, path, ok=True):
            trial = subprocess.run(
                [*command, mode, path], cwd=ROOT, timeout=60, capture_output=True
            )
            self.assertEqual(trial.returncode == 0, ok, trial.stderr)
            if ok:
                report = json.loads((path / "report.json").read_bytes())
                self.assertFalse(report["device_requested"] or report["deployment_permitted"])
                self.assertEqual(report["operator"]["action"], "not_requested")
                return report["action"]

        tiny.write(catalog, f.catalog)
        self.assertEqual(run("--out", f.root / "incomplete"), "review_checkpoint")
        self.review()
        tiny.write(catalog, f.catalog)
        result = f.root / "matched"
        self.assertEqual(run("--out", result), "profile_and_tune")
        self.assertEqual(run("--replay", result), "profile_and_tune")
        tiny.write(f.src / "video_preprocessor_config.json", {"patch_size": 9})
        run("--replay", result, ok=False)
