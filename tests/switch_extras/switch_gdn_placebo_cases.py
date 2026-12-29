"""Functional dispatch controls only. All artifacts stay in temporary directories."""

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
    import switch_gdn_placebo as control
    import switch_hybrid_cpu as cpu
finally:
    sys.path.pop(0)

PINS = dict(evidence_sha256=hashlib.sha256(b"test only").hexdigest(), commit="a" * 40)


class StaticControl(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name) / "control"

    def test_pinned_runtime_single_kernel_line_and_reproducibility(self):
        chunk = delivery._render("chunk", **PINS)
        report = control.build(self.folder, **PINS)
        self.assertEqual(report, control.verify(self.folder, **PINS))
        self.assertEqual(report, control.build(self.folder.parent / "copy", **PINS))
        self.assertEqual(report["package"], "mst-switch-gdn-placebo-1.0.0")
        self.assertEqual(report["kind"], "placebo")
        with zipfile.ZipFile(self.folder / report["archive"]) as z:
            members = {key: z.read(report["package"] + "/" + key) for key in chunk}
            self.assertEqual(len(z.namelist()), len(members))
        manifest = json.loads(members["MANIFEST.json"])
        baseline = json.loads(chunk["MANIFEST.json"])
        self.assertEqual(manifest["diagnostic"]["source_payload"], baseline["payload"])
        self.assertEqual(manifest["diagnostic"]["purpose"], "cpu-dispatch-control")
        for key in ("source_contract", "activation", "rollback", "evidence"):
            self.assertEqual(manifest[key], baseline[key])
        for key in ("npu_candidate", "deployment_permitted"):
            self.assertFalse(manifest[key])
            self.assertFalse(report[key])
        for v in report["validators"].values():
            self.assertFalse(v["static_identity_valid"])
            self.assertIn("image_digest", v["error"])
        for key, pin in manifest["payload"].items():
            self.assertEqual(hashlib.sha256(members[key]).hexdigest(), pin)
        before, after = chunk["kernel.py"].splitlines(), members["kernel.py"].splitlines()
        self.assertEqual(len(before), len(after))
        self.assertEqual(
            [(a, b) for a, b in zip(before, after) if a != b],
            [
                (
                    b"    return range(start, n if (start, stop) == (1, CHUNK) else stop)",
                    b"    return range(start, stop)",
                )
            ],
        )
        self.assertEqual(chunk, delivery._render("chunk", **PINS))
        self.assertNotIn("placebo", delivery.ENTRIES)
        with self.assertRaises(FileExistsError):
            control.build(self.folder, **PINS)

    def test_source_drift_mixed_packages_stale_pins_and_archive_tampering(self):
        source = delivery._render("chunk", **PINS)["kernel.py"]
        for changed in (
            source + b"\n",
            source + source,
            source.replace(b"return range", b"return list"),
        ):
            with self.assertRaises(ValueError):
                control._full_rows(changed)
        report = control.build(self.folder, **PINS)
        with self.assertRaises(ValueError):
            delivery.verify("chunk", self.folder, **PINS)
        for key, value in (("commit", "b" * 40), ("evidence_sha256", "d" * 64)):
            with self.assertRaises(ValueError):
                control.verify(self.folder, **dict(PINS, **{key: value}))
        archive = self.folder / report["archive"]
        original = archive.read_bytes()
        archive.write_bytes(original + b"trailing data")
        with self.assertRaises(ValueError):
            control.verify(self.folder, **PINS)
        archive.write_bytes(original)
        (self.folder / report["package"] / "kernel.py").write_bytes(
            b"raise AssertionError('untrusted')"
        )
        with self.assertRaises(ValueError):
            with control.applied(self.folder, object(), **PINS):
                self.fail("loaded untrusted package")


class ModelControl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            versions = tuple(importlib.metadata.version(k) for k in ("torch", "transformers"))
        except importlib.metadata.PackageNotFoundError as e:
            raise unittest.SkipTest("optional local CPU dependencies missing") from e
        if versions not in (("2.8.0", "4.57.6"), ("2.8.0+cpu", "4.57.6")):
            raise unittest.SkipTest("requires the reviewed local runtime")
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

        if torch.__version__ != delivery.TORCH:
            raise unittest.SkipTest("requires the pinned CPU wheel")
        cls.torch = torch
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        rng = torch.random.default_generator
        cls.addClassCleanup(rng.set_state, rng.get_state())
        rng.manual_seed(719)
        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        root = Path(work.name)
        base = SimpleNamespace(vocab_size=128, hidden_size=32, intermediate_size=64)
        _, cls.model = cpu.target(root, base)
        cls.blocks = [cls.model.model.layers[i].linear_attn for i in (0, 2)]
        cls.originals = [x.chunk_gated_delta_rule for x in cls.blocks]
        cls.control, cls.chunk = root / "placebo", root / "chunk"
        cls.report = control.build(cls.control, **PINS)
        delivery.build("chunk", cls.chunk, **PINS)

    def run_model(self, n):
        with self.torch.inference_mode():
            result = self.model(input_ids=self.torch.arange(n, device="cpu")[None], use_cache=True)
            cache = result.past_key_values
            states = [t for i in (0, 2) for t in (cache.conv_states[i], cache.recurrent_states[i])]
            return [x.numpy().tobytes() for x in (result.logits, *states)]

    def test_same_dispatch_boundary_complete_native_outputs_and_rollback(self):
        for n in (5, 63, 64, 65):
            native = self.run_model(n)
            for kind in ("chunk", "placebo"):
                guard = (
                    control.applied(self.control, self.model, **PINS)
                    if kind == "placebo"
                    else delivery.applied("chunk", self.chunk, self.model, **PINS)
                )
                with self.subTest(n=n, kind=kind), patch.dict(os.environ, {control.SWITCH: "1"}):
                    with guard as stats:
                        self.assertTrue(stats["active"])
                        self.assertEqual(self.run_model(n), native)
                    self.assertTrue(stats["restored"])
                    self.assertEqual(
                        (stats["hit"], stats["fallback"]), (2, 0) if n < 64 else (0, 2)
                    )
                    for event in stats["events"]:
                        self.assertEqual(event["kind"], kind)
                        if kind == "placebo":
                            self.assertEqual(event["kernel_sha256"], self.report["kernel_sha256"])
                    for block, original in zip(self.blocks, self.originals):
                        self.assertIs(block.chunk_gated_delta_rule, original)

    def test_default_disabled_and_exceptions_restore_identity(self):
        with patch.dict(os.environ):
            os.environ.pop(control.SWITCH, None)
            with control.applied(self.control, self.model, **PINS) as disabled:
                self.run_model(16)
            self.assertFalse(disabled["active"])
            self.assertEqual(
                (disabled["hit"], disabled["fallback"], disabled["events"]), (0, 0, [])
            )
            os.environ[control.SWITCH] = "1"
            with self.assertRaisesRegex(RuntimeError, "caller"):
                with control.applied(self.control, self.model, **PINS) as active:
                    with self.assertRaisesRegex(ValueError, "already patched"):
                        with delivery.applied("chunk", self.chunk, self.model, **PINS):
                            self.fail("stacked interventions")
                    raise RuntimeError("caller")
        self.assertTrue(disabled["restored"] and active["restored"])
        for block, original in zip(self.blocks, self.originals):
            self.assertIs(block.chunk_gated_delta_rule, original)
        self.assertFalse(any(k.startswith("mst_gdn_") for k in sys.modules))
