"""Local, seeded CPU models only. No pre-existing checkpoints are required."""

import importlib.metadata
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_pair_model as pair


class Bounds(unittest.TestCase):
    def test_limit_precedes_inventory_and_framework_calls(self):
        with patch.object(pair.checkpoint, "inventory") as scan:
            for value in (0, True, pair.MAX_PARAMETERS + 1):
                with self.assertRaises(ValueError):
                    pair.load(".", dict(parameter_count=value))
            scan.assert_not_called()


class PairModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        env = patch.dict(
            os.environ,
            TORCH_DEVICE_BACKEND_AUTOLOAD="0",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
        )
        env.start()
        cls.addClassCleanup(env.stop)
        path = patch.object(sys, "path", [SCRIPTS, *sys.path])
        path.start()
        cls.addClassCleanup(path.stop)
        try:
            if importlib.metadata.version("transformers") != "4.57.6":
                raise unittest.SkipTest("requires the reviewed Transformers sources")
            import torch
        except (importlib.metadata.PackageNotFoundError, ModuleNotFoundError):
            raise unittest.SkipTest("local CPU model dependencies unavailable")
        if torch.__version__ != "2.8.0+cpu":
            raise unittest.SkipTest("requires torch 2.8.0+cpu")
        from transformers.models.qwen3.modeling_qwen3 import Qwen3Config, Qwen3ForCausalLM
        from switch_hybrid_cpu import target
        from switch_pair_intake import intake
        from switch_qwen_cpu import _checkpoint

        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        cls.paths = {side: root / side for side in ("source", "target")}
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cfg = Qwen3Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=128,
            attn_implementation="eager",
        )
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(719)
            for side, (config, model) in zip(
                cls.paths, ((cfg, Qwen3ForCausalLM(cfg)), target(root, cfg))
            ):
                _checkpoint(cls.paths[side], dict(config.to_dict(), dtype="float32"), model)
                (cls.paths[side] / "modeling.py").write_text("raise AssertionError()")
        report = intake(*cls.paths.values())
        cls.manifests = report["manifests"]
        cls.layouts = {k: v["layer_types"] for k, v in report["architectures"].items()}
        cls.tokens = [7, 99, 51, 6, 12]

    def load(self, side):
        return pair.load(self.paths[side], self.manifests[side])

    def test_one_file_and_shards_restore_the_same_logical_state(self):
        from safetensors.torch import save_file
        from switch_state_capture import weights

        model = self.load("source")
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
                (path / name).write_bytes((self.paths["source"] / name).read_bytes())
            save_file(model.state_dict(), str(path / "model.safetensors"))
            inventory = pair.checkpoint.inventory(path)
            self.assertTrue(pair.eligible(inventory))
            self.assertEqual(inventory["shards"], 1)
            self.assertEqual(weights(pair.load(path, inventory)), weights(model))
            with self.assertRaises(ValueError):
                pair.load(path, self.manifests["source"])

    def test_official_head_dispatch_all_layers_and_rollback(self):
        for side in self.paths:
            with self.subTest(side=side):
                model = self.load(side)
                result = pair.check(model, self.tokens, self.layouts[side])
                self.assertEqual(result["weights_sha256"], self.manifests[side]["weights_sha256"])
                self.assertTrue(result["passed"] and result["restored"])
                self.assertTrue(result["states_equal"] and result["tokens_equal"])
                self.assertEqual(result["steps"], 4)
                self.assertLessEqual(result["max_abs"], 1e-5)
                self.assertEqual(result["native_rows"], [5, 1, 1, 1])
                self.assertEqual(result["kept_rows"], [1, 1, 1, 1])
                self.assertEqual(result["rollback_rows"], result["native_rows"])
                self.assertEqual(result["rollback_sha256"], result["native_sha256"])
                self.assertFalse(result["deployment_permitted"] or result["performance_evidence"])
                self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_one_command_real_switch_fresh_state_and_replay_without_retiming(self):
        import switch_pair_run as flow
        import switch_pair_timing as timing

        with tempfile.TemporaryDirectory() as tmp:
            src, dst = self.paths["source"], self.paths["target"]
            out = Path(tmp)
            stored = flow.run(src, dst, out)
            info = stored["record"]
            self.assertEqual(info["facts"]["action"], "measure")
            self.assertTrue(info["facts"]["quality"]["passed"])
            self.assertEqual(info["facts"]["cover"]["changed_interfaces"], 6)
            self.assertTrue(info["decision"]["timing"]["passed"])
            self.assertEqual(info["decision"]["timing"]["arms"]["new_last"]["requests"], 12)
            self.assertFalse(info["facts"]["performance_evidence"])
            with patch.object(timing, "measure", side_effect=AssertionError):
                replay = flow.run(src, dst, out, replay=stored["sha256"])
                self.assertEqual(replay, stored)
                labels = out / "counterexamples.jsonl"
                labels.write_text(
                    "".join(
                        json.dumps(
                            dict(
                                input_ids=[i, 2, 3],
                                expected_ids=[0, 0, 0, 0],
                                category="deliberate_miss",
                            )
                        )
                        + "\n"
                        for i in [3, 4]
                    ),
                    encoding="utf-8",
                )
                bad = flow.run(src, dst, out, samples=labels)
                self.assertEqual(bad["record"]["decision"]["action"], "quality_veto")
                self.assertIsNone(bad["record"]["measured"])

    def test_stale_manifest_and_unreviewed_dispatch_are_rejected(self):
        source = self.paths["source"]
        with self.assertRaises(ValueError):
            pair.load(source, self.manifests["target"])
        path = source / "config.json"
        original = path.read_bytes()
        self.addCleanup(path.write_bytes, original)
        path.write_text(json.dumps(dict(json.loads(original), attn_implementation="sdpa")))
        with self.assertRaises(ValueError):
            self.load("source")
        with self.assertRaises(ValueError):
            pair.load(source, pair.checkpoint.inventory(source))

    def test_layout_inputs_and_drift(self):
        model = self.load("source")
        layout = self.layouts["source"]
        for tokens, kinds, steps in (
            (self.tokens, self.layouts["target"], 1),
            ([1], layout, 1),
            ([1, 128], layout, 1),
            ([True, 1], layout, 1),
            ([1] * 126, layout, 3),
            (self.tokens, layout, False),
        ):
            with self.assertRaises(ValueError):
                pair.check(model, tokens, kinds, decode_steps=steps)
        import torch

        with torch.no_grad():
            model.lm_head.weight[0, 0].add_(1)
        with self.assertRaises(ValueError):
            pair.check(model, self.tokens, layout)

    def test_equal_greedy_tokens_do_not_hide_large_logit_drift(self):
        model = self.load("target")

        def offset(module, args, kwargs, out):
            if kwargs.get("logits_to_keep") == 1:
                out.logits = out.logits + 0.125

        with model.register_forward_hook(offset, with_kwargs=True):
            result = pair.check(model, self.tokens, self.layouts["target"], decode_steps=1)
        self.assertTrue(result["tokens_equal"] and result["states_equal"] and result["restored"])
        self.assertGreater(result["max_abs"], 0.1)
        self.assertFalse(result["passed"])

    def test_last_cached_state_matters_even_after_the_last_greedy_token(self):
        model = self.load("target")

        def perturb(module, args, kwargs, out):
            if kwargs.get("logits_to_keep") == 1 and kwargs["past_key_values"] is not None:
                out.past_key_values.recurrent_states[0].add_(0.25)

        with model.register_forward_hook(perturb, with_kwargs=True):
            result = pair.check(model, self.tokens, self.layouts["target"], decode_steps=1)
        self.assertTrue(result["tokens_equal"] and result["restored"])
        self.assertLessEqual(result["max_abs"], 1e-5)
        self.assertFalse(result["states_equal"] or result["passed"])

    def test_unused_nonfinite_logits_and_ignored_keep_leave_no_hooks(self):
        model = self.load("source")
        original = model.forward

        def invalid(*args, **kwargs):
            out = original(*args, **kwargs)
            if kwargs.get("logits_to_keep") == 0:
                out.logits[:, 0] = float("nan")
            return out

        def ignored(*args, **kwargs):
            kwargs.pop("logits_to_keep", None)
            return original(*args, **kwargs)

        for broken in (invalid, ignored):
            with patch.object(model, "forward", broken), self.assertRaises(ValueError):
                pair.check(model, self.tokens, self.layouts["source"])
            self.assertFalse(model.lm_head._forward_pre_hooks)
            self.assertTrue(all(not layer._forward_hooks for layer in model.model.layers))
