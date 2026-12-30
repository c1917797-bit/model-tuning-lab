"""Verify the reversible continuation archive and its isolated tiny CPU worker."""

import functools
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
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    import switch_prefill_delivery as delivery
    import switch_prefill_probe as probe


PINS = dict(evidence_sha256=hashlib.sha256(b"synthetic continuation").hexdigest(), commit="a" * 40)


class Archive(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.home = Path(work.name)
        self.out = self.home / "delivery"
        self.report = delivery.build(self.out, **PINS)

    def test_exact_rebuild_and_no_official_image(self):
        row = self.report
        self.assertEqual(delivery.verify(self.out, **PINS), row)
        self.assertEqual(delivery.build(self.home / "again", **PINS), row)
        with self.assertRaises(FileExistsError):
            delivery.build(self.out, **PINS)
        self.assertEqual(row["package"], "mst-switch-prefill-state-1.0.0")
        self.assertEqual(row["archive"], row["package"] + ".zip")
        self.assertEqual((row["status"], row["backend"]), ("partial-component", "cpu"))
        for field in ("deployment_permitted", "npu_candidate", "device_compiled"):
            self.assertIs(row[field], False)
        self.assertEqual(set(row["validators"]), {"skill", "repository"})
        for check in row["validators"].values():
            self.assertFalse(check["static_identity_valid"])
            self.assertIn("image_digest", check["error"])
        archive = self.out / row["archive"]
        self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), row["archive_sha256"])
        with zipfile.ZipFile(archive) as z:
            prefix = row["package"] + "/"
            files = ("kernel.py", "patch.py", "sitecustomize.py", "run_with_patch.sh")
            self.assertEqual(z.namelist(), sorted(prefix + f for f in (*files, "MANIFEST.json")))
            manifest = json.loads(z.read(prefix + "MANIFEST.json"))
            self.assertEqual(manifest["treatment"]["switch"], "MST_PREFILL_STATE_ENABLE")
            self.assertEqual(
                manifest["payload"],
                {f: hashlib.sha256(z.read(prefix + f)).hexdigest() for f in files},
            )
            for key, value in PINS.items():
                self.assertEqual(manifest["evidence"][key], value)
            source = manifest["source_contract"]
            self.assertIsNone(source["image_digest"])
            self.assertEqual(source["layers"], [0, 2])
            self.assertEqual(source["live_method"], "forward")
            self.assertEqual(source["guard_entry"], "chunk_gated_delta_rule")
            self.assertEqual(source["guard_object"], "Qwen3NextForCausalLM.forward")
            runtime = (SCRIPTS / "switch_prefill_runtime.py").read_text(encoding="utf-8-sig")
            self.assertEqual(z.read(prefix + "kernel.py"), runtime.encode())

    def test_pins_and_upstream_guard_cannot_be_substituted(self):
        for pins in (
            dict(PINS, commit="bad"),
            dict(PINS, commit="b" * 40),
            dict(PINS, evidence_sha256="0" * 64),
            dict(PINS, evidence_sha256="e" * 64),
        ):
            with self.assertRaises(ValueError):
                delivery.verify(self.out, **pins)
        # A re-rendered guard with a weaker thread check is invalid even at build time.
        original = delivery.patch._template

        def altered(*args, **kwargs):
            return original(*args, **kwargs).replace(
                b"get_num_threads() == 1", b"get_num_threads() > 0"
            )

        with patch.object(delivery.patch, "_template", altered):
            with self.assertRaisesRegex(ValueError, "target guard"):
                delivery.build(self.home / "unsafe", **PINS)
        self.assertFalse((self.home / "unsafe").exists())

    @patch.dict(os.environ, {delivery.SWITCH: "1"})
    def test_no_execution_or_import_of_an_altered_payload(self):
        for key in (
            "kernel.py",
            "patch.py",
            "sitecustomize.py",
            "extra.py",
            "MANIFEST.json",
            "zip",
        ):
            with self.subTest(key=key):
                out = self.home / key
                row = delivery.build(out, **PINS)
                path = out / row["archive"] if key == "zip" else out / row["package"] / key
                path.write_bytes(b"raise AssertionError('must not execute')")
                with self.assertRaises(ValueError):
                    delivery.verify(out, **PINS)
                with self.assertRaises(ValueError):
                    with delivery.applied(out, object(), **PINS):
                        self.fail("loaded altered code")


class Worker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            if importlib.metadata.version("transformers") != "4.57.6":
                raise unittest.SkipTest("requires the reviewed Qwen3Next CPU module")
            importlib.metadata.version("torch")
        except importlib.metadata.PackageNotFoundError as exc:
            raise unittest.SkipTest("requires optional CPU packages") from exc
        env = patch.dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        )
        env.start()
        cls.addClassCleanup(env.stop)
        import torch

        if torch.__version__ != "2.8.0+cpu":
            raise unittest.SkipTest("requires pinned CPU-only torch")
        cls.torch = torch
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name)
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(719)
            base = SimpleNamespace(vocab_size=128, hidden_size=32, intermediate_size=64)
            _, cls.model = probe.target(root, base)
            cls.ids = (torch.arange(17).reshape(1, 17) * 13 + 7) % base.vocab_size
        cls.blocks = [cls.model.model.layers[i].linear_attn for i in (0, 2)]
        cls.out = root / "delivery"
        cls.report = delivery.build(cls.out, **PINS)

    def scope(self):
        return delivery.applied(self.out, self.model, **PINS)

    def request(self):
        cache = None
        outputs = []
        with self.torch.inference_mode():
            for ids in self.ids.split((8, 8, 1), dim=1):
                result = probe._paths(self.model, ids.contiguous(), cache)
                cache = result.past_key_values
                outputs.append(result.logits)
            return self.torch.cat(outputs, dim=1)

    def restored(self, stats):
        self.assertTrue(stats["restored"])
        self.assertTrue(all("forward" not in vars(m) for m in self.model.modules()))
        self.assertFalse(
            any(m._forward_hooks or m._forward_pre_hooks for m in self.model.modules())
        )
        self.assertFalse(
            any(s.startswith(("mst_prefill_", "mst_gdn_prefill_")) for s in sys.modules)
        )

    def test_switch_scope_markers_numerics_and_native_recovery(self):
        native = self.request()
        with self.torch.inference_mode():
            reference = probe._paths(self.model, self.ids, None).logits
        self.assertFalse(self.torch.allclose(reference, native, atol=1e-5, rtol=0))
        for value in (None, "0", "true", "1"):
            with self.subTest(switch=value), patch.dict(os.environ):
                if value is None:
                    os.environ.pop(delivery.SWITCH, None)
                else:
                    os.environ[delivery.SWITCH] = value
                active = value == "1"
                with self.scope() as stats:
                    self.assertIs(stats["active"], active)
                    self.assertFalse(stats["restored"])
                    for block in self.blocks:
                        self.assertEqual("forward" in vars(block), active)
                    result = self.request()
                self.restored(stats)
                self.assertEqual(stats["pid"], os.getpid())
                self.assertTrue(self.torch.equal(self.request(), native))
                if not active:
                    self.assertTrue(self.torch.equal(result, native))
                    self.assertEqual((stats["hit"], stats["fallback"], stats["events"]), (0, 0, []))
                    continue
                self.assertTrue(self.torch.allclose(result, reference, atol=1e-5, rtol=0))
                self.assertEqual((stats["hit"], stats["fallback"]), (2, 4))
                self.assertEqual(
                    [(e["event"], e["hit"], e["fallback"]) for e in stats["events"]],
                    [
                        ("MST_PREFILL_ACTIVE", 0, 0),
                        ("MST_PREFILL_FALLBACK", 0, 1),
                        ("MST_PREFILL_HIT", 1, 2),
                        ("MST_PREFILL_ROLLBACK", 2, 4),
                    ],
                )
                for event in stats["events"]:
                    self.assertEqual(
                        (event["pid"], event["kind"], event["role"]),
                        (os.getpid(), "prefill", "cpu-worker"),
                    )
                    for field in (
                        "source_sha256",
                        "kernel_sha256",
                        "patch_sha256",
                        "manifest_sha256",
                    ):
                        self.assertEqual(event[field], self.report[field])

    @patch.dict(os.environ, {delivery.SWITCH: "1"})
    def test_explicit_mask_rejected_before_block_entry_and_clean_exit(self):
        with (
            self.assertRaisesRegex(ValueError, "expected unmasked CPU inference"),
            self.torch.inference_mode(),
        ):
            with self.scope() as stats:
                self.model(
                    input_ids=self.ids,
                    past_key_values=None,
                    attention_mask=self.torch.ones_like(self.ids),
                    use_cache=True,
                )
        self.restored(stats)
        self.assertEqual((stats["hit"], stats["fallback"]), (0, 0))
        self.assertEqual(
            [e["event"] for e in stats["events"]], ["MST_PREFILL_ACTIVE", "MST_PREFILL_ROLLBACK"]
        )

    @patch.dict(os.environ, {delivery.SWITCH: "1"})
    def test_caller_exception_stacking_and_borrowed_wrapper(self):
        with self.assertRaisesRegex(RuntimeError, "caller exit"):
            with self.scope() as stats:
                borrowed = self.blocks[0].forward
                self.request()
                with self.assertRaises(ValueError), self.scope():
                    self.fail("stacked installation")
                raise RuntimeError("caller exit")
        self.restored(stats)
        self.assertEqual(stats["events"][-1]["event"], "MST_PREFILL_ROLLBACK")
        with self.assertRaises(ValueError):
            borrowed(None)

    def test_reject_wrong_version_source_threads_layout_and_foreign_plugin(self):
        hf = sys.modules[delivery.gdn.norm.MODULE]
        for owner, key, value in (
            (self.torch, "__version__", "unreviewed"),
            (self.torch, "get_num_threads", lambda: 2),
            (hf, "__file__", __file__),
            (self.model.config, "linear_num_value_heads", 8),
            (self.blocks[1], "chunk_gated_delta_rule", lambda: None),
        ):
            with self.subTest(target=key), patch.object(owner, key, value):
                with self.assertRaises(ValueError), self.scope():
                    self.fail("unreviewed live inputs")

    def test_foreign_class_wrapper_cannot_borrow_the_native_entry_identity(self):
        owner = type(self.model)
        original = owner.forward

        @functools.wraps(original)
        def foreign(*args, **kwargs):
            return original(*args, **kwargs)

        with patch.object(owner, "forward", foreign):
            with self.assertRaisesRegex(ValueError, "model entry"), self.scope():
                self.fail("unreviewed model entry installed")


if __name__ == "__main__":
    unittest.main()
