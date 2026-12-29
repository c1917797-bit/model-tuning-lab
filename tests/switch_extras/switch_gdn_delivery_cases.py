"""Static package replay and scoped real tiny-model dispatch, never a service claim."""

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
try:
    import switch_gdn_delivery as delivery
    import switch_hybrid_cpu as cpu
finally:
    sys.path.pop(0)


PINS = dict(evidence_sha256=hashlib.sha256(b"test only").hexdigest(), commit="a" * 40)
KINDS = ("conv", "chunk")


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def test_isolated_deterministic_archives_and_closed_image_gates(self):
        seen = set()
        for kind in KINDS:
            path = self.root / kind
            report = delivery.build(kind, path, **PINS)
            self.assertEqual(delivery.verify(kind, path, **PINS), report)
            self.assertEqual(delivery.build(kind, self.root / (kind + "-2"), **PINS), report)
            with self.assertRaises(FileExistsError):
                delivery.build(kind, path, **PINS)
            for key in ("npu_candidate", "device_compiled", "deployment_permitted"):
                self.assertIs(report[key], False)
            self.assertEqual(set(report["validators"]), {"skill", "repository"})
            for check in report["validators"].values():
                self.assertFalse(check["static_identity_valid"])
                self.assertIn("image_digest", check["error"])
            name = report["package"]
            archive = path / report["archive"]
            self.assertEqual(report["archive"], name + ".zip")
            self.assertEqual(
                report["archive_sha256"], hashlib.sha256(archive.read_bytes()).hexdigest()
            )
            with zipfile.ZipFile(archive) as z:
                docs = {
                    "MANIFEST.json",
                    "patch.py",
                    "kernel.py",
                    "sitecustomize.py",
                    "run_with_patch.sh",
                }
                self.assertEqual(z.namelist(), sorted(name + "/" + key for key in docs))
                manifest = json.loads(z.read(name + "/MANIFEST.json"))
                self.assertIsNone(manifest["source_contract"]["image_digest"])
                self.assertEqual(manifest["source_contract"]["live_method"], delivery.ENTRIES[kind])
                self.assertEqual(manifest["source_contract"]["layers"], [0, 2])
                for key, value in PINS.items():
                    self.assertEqual(manifest["evidence"][key], value)
                kernel = (delivery.KERNELS / (kind + ".py")).read_text(encoding="utf-8-sig")
                self.assertEqual(z.read(name + "/kernel.py"), kernel.encode())
                seen.add(report["kernel_sha256"])
        self.assertEqual(len(seen), 2)

    def test_independent_inputs_required_before_loading(self):
        out = self.root / "staging"
        for key, value in (("commit", "a" * 9), ("evidence_sha256", "0" * 64)):
            with self.assertRaises(ValueError):
                delivery.build("conv", out, **dict(PINS, **{key: value}))
        with self.assertRaises(ValueError):
            delivery.build("../conv", out, **PINS)
        self.assertFalse(out.exists())
        delivery.build("conv", out, **PINS)
        for key, value in (("commit", "b" * 40), ("evidence_sha256", "c" * 64)):
            with self.assertRaises(ValueError):
                delivery.verify("conv", out, **dict(PINS, **{key: value}))
        with self.assertRaises(ValueError):
            delivery.verify("chunk", out, **PINS)

    def test_tampering_never_runs_even_with_the_switch_enabled(self):
        for key in (
            "patch.py",
            "kernel.py",
            "sitecustomize.py",
            "other.py",
            "MANIFEST.json",
            "zip",
        ):
            out = self.root / key
            report = delivery.build("conv", out, **PINS)
            path = out / report["archive"] if key == "zip" else out / report["package"] / key
            path.write_bytes(b"raise AssertionError('must never execute')")
            with self.subTest(key=key), patch.dict(os.environ, {delivery.SWITCH: "1"}):
                with self.assertRaises(ValueError):
                    delivery.verify("conv", out, **PINS)
                with self.assertRaises(ValueError):
                    with delivery.applied("conv", out, object(), **PINS):
                        self.fail("loaded altered package")


class ScopedRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            versions = tuple(importlib.metadata.version(k) for k in ("torch", "transformers"))
        except importlib.metadata.PackageNotFoundError as exc:
            raise unittest.SkipTest("requires the local CPU extras") from exc
        if versions[1] != delivery.norm.VERSION:
            raise unittest.SkipTest("requires pinned local CPU extras")
        env = patch.dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TORCH_DEVICE_BACKEND_AUTOLOAD="0",
            HF_HUB_DISABLE_TELEMETRY="1",
        )
        env.start()
        cls.addClassCleanup(env.stop)
        import torch

        # Wheel metadata may omit the CPU local version suffix.
        if torch.__version__ != delivery.TORCH:
            raise unittest.SkipTest("requires pinned local CPU extras")
        from transformers.models.qwen3_next import modeling_qwen3_next as backend

        cls.torch, cls.hf = torch, backend
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        rng = torch.random.default_generator
        cls.addClassCleanup(rng.set_state, rng.get_state())
        rng.manual_seed(719)
        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.root = Path(work.name)
        base = SimpleNamespace(vocab_size=128, hidden_size=32, intermediate_size=64)
        _, cls.model = cpu.target(cls.root, base)
        cls.blocks = [cls.model.model.layers[i].linear_attn for i in (0, 2)]
        cls.reports = {k: delivery.build(k, cls.root / k, **PINS) for k in KINDS}

    def scope(self, kind):
        return delivery.applied(kind, self.root / kind, self.model, **PINS)

    def assert_native(self):
        for block in self.blocks:
            for key in delivery.ENTRIES.values():
                self.assertIs(vars(block)[key], getattr(self.hf, "torch_" + key))
        self.assertFalse(any(k.startswith("mst_gdn_") for k in sys.modules))

    def run_model(self):
        t = self.torch
        with t.inference_mode():
            first = self.model(input_ids=t.arange(16, device="cpu").reshape(1, -1), use_cache=True)
            last = self.model(
                input_ids=t.tensor([[1]], device="cpu"),
                use_cache=True,
                past_key_values=first.past_key_values,
            )
            return first.logits.numpy().tobytes(), last.logits.numpy().tobytes()

    def test_disabled_native_and_enabled_single_intervention(self):
        expected = self.run_model()
        for kind in KINDS:
            entry = delivery.ENTRIES[kind]
            for value in (None, "0", "true", "1"):
                with self.subTest(kind=kind, switch=value), patch.dict(os.environ):
                    if value is None:
                        os.environ.pop(delivery.SWITCH, None)
                    else:
                        os.environ[delivery.SWITCH] = value
                    active = value == "1"
                    with self.scope(kind) as stats:
                        self.assertIs(stats["active"], active)
                        for block in self.blocks:
                            for key in delivery.ENTRIES.values():
                                original = getattr(self.hf, "torch_" + key)
                                self.assertIs(
                                    vars(block)[key] is not original, active and entry == key
                                )
                        self.assertEqual(self.run_model(), expected)
                    self.assert_native()
                    self.assertTrue(stats["restored"])
                    self.assertEqual(stats["pid"], os.getpid())
                    self.assertEqual((stats["hit"], stats["fallback"]), (2 if active else 0, 0))
                    tags = ["MST_GDN_ACTIVE", "MST_GDN_HIT", "MST_GDN_ROLLBACK"]
                    self.assertEqual([e["event"] for e in stats["events"]], tags if active else [])
                    for event in stats["events"]:
                        self.assertEqual(
                            (event["pid"], event["kind"], event["role"]),
                            (os.getpid(), kind, "cpu-worker"),
                        )
                        for key in ("source", "manifest", "kernel", "patch"):
                            field = key + "_sha256"
                            self.assertEqual(event[field], self.reports[kind][field])

    @patch.dict(os.environ, {delivery.SWITCH: "1"})
    def test_stacking_borrowed_wrapper_fallback_and_exception_rollback(self):
        t = self.torch
        with self.assertRaisesRegex(RuntimeError, "caller error"):
            with self.scope("conv") as stats, t.inference_mode():
                fn = self.blocks[0].causal_conv1d_update
                for kind in KINDS:
                    with self.assertRaisesRegex(ValueError, "already patched"):
                        with self.scope(kind):
                            self.fail("stacked patch")
                for _ in range(2):
                    fn(t.ones(1, 544, 2), t.zeros(1, 544, 4), t.ones(544, 4))
                raise RuntimeError("caller error")
        self.assertTrue(stats["restored"])
        self.assertEqual((stats["hit"], stats["fallback"]), (0, 2))
        self.assertEqual(
            [e["event"] for e in stats["events"]],
            ["MST_GDN_ACTIVE", "MST_GDN_FALLBACK", "MST_GDN_ROLLBACK"],
        )
        self.assert_native()
        with self.assertRaisesRegex(ValueError, "outside"):
            fn()

    @patch.dict(os.environ, {delivery.SWITCH: "1"})
    def test_reject_modified_model_runtime_or_matching_foreign_symbols(self):
        def must_reject():
            with self.assertRaises(ValueError):
                with self.scope("chunk"):
                    self.fail("unsafe activation")

        for obj, key, value in (
            (self.torch, "__version__", "other"),
            (self.torch, "get_num_threads", lambda: 2),
            (self.hf, "__file__", __file__),
            (self.model.config, "linear_num_value_heads", 8),
            (self.blocks[1], "causal_conv1d_update", lambda: None),
        ):
            with patch.object(obj, key, value):
                must_reject()

        def foreign(*args, **kwargs):
            self.fail("unreviewed callable")

        with (
            patch.object(self.hf, "torch_chunk_gated_delta_rule", foreign),
            patch.object(self.blocks[0], "chunk_gated_delta_rule", foreign),
            patch.object(self.blocks[1], "chunk_gated_delta_rule", foreign),
        ):
            must_reject()
        try:
            self.model.double()
            must_reject()
        finally:
            self.model.float()
        self.assert_native()
