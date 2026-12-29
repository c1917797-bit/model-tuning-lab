"""Offline monkeypatch contract checks, including explicit test-owned live modules."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import switch_codegen  # noqa: E402
import switch_graph  # noqa: E402
import switch_patch as delivery  # noqa: E402


def reviewed(source, owner=None):
    return dict(
        module="test_gate",
        owner=owner,
        entry="gate",
        source_sha256=hashlib.sha256(source).hexdigest(),
        review_sha256=hashlib.sha256(b"unit test only").hexdigest(),
        task=delivery.TASK,
        reviewed=True,
    )


class PatchCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.operator = cls.root / "operator"
        cls.out = cls.root / "patch"
        demo = ROOT / "examples/switch_graph"
        (task,) = switch_graph.analyze(demo / "modeling.py", demo / "catalog.json")[
            "generation_tasks"
        ]
        switch_codegen.generate(task, cls.operator)
        cls.result = delivery.build(cls.operator, cls.out)

    def test_hot_rollback_disabled_restart_and_blocked_delivery(self):
        result = self.result
        json.dumps(result, allow_nan=False)
        self.assertTrue(result["activated"] and result["rollback"])
        self.assertFalse(result["deployment_permitted"])
        self.assertFalse(result["device_compiled"])
        self.assertFalse(result["npu_candidate"])
        self.assertEqual(result["backend"], "cpu")
        self.assertEqual(len(result["validators"]), 2)
        for check in result["validators"].values():
            self.assertFalse(check["static_identity_valid"])
            self.assertIn("image_digest", check["error"])
        self.assertEqual(result["probes"]["disabled"]["events"], [])
        self.assertEqual(result["probes"]["uninstalled"]["events"], [])
        hot = result["probes"]["enabled"]
        self.assertEqual(hot["events"][1]["stats"]["cpu"], 1)
        self.assertEqual(hot["events"][-1]["event"], "MST_GATE_ROLLBACK")
        self.assertLess(hot["max_error"], 2e-6)
        self.assertEqual(
            Path(result["archive"]).read_bytes(), delivery._zip(delivery._render(None))
        )
        with self.assertRaises(FileExistsError):
            delivery.build(self.operator, self.out)

    def test_tampered_package_never_executes(self):
        for name in ("sitecustomize.py", "patch.py", "operator/adapter.py", "extra.py", "zip"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as work:
                out = Path(work) / "patch"
                shutil.copytree(self.out, out)
                pkg = out / delivery.NAME
                if name == "zip":
                    (out / (delivery.NAME + ".zip")).write_bytes(b"corrupt")
                else:
                    path = pkg / name
                    path.write_bytes(b"raise RuntimeError('untrusted')\n")
                    manifest = pkg / "MANIFEST.json"
                    data = json.loads(manifest.read_bytes())
                    data["payload"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
                    manifest.write_bytes(delivery._json(data))
                with (
                    patch.object(delivery, "_probe", side_effect=AssertionError),
                    self.assertRaises(ValueError),
                ):
                    delivery.verify(out)

    def test_wrong_graph_and_invalid_binding(self):
        operator = self.root / "mismatch"
        switch_codegen.generate(dict(delivery.TASK, node="n73"), operator)
        with self.assertRaisesRegex(ValueError, "operator"):
            delivery.build(operator, self.root / "unused")
        for invalid in (
            dict(module="a.//b"),
            dict(entry="__del__"),
            dict(owner="not.Class"),
            dict(reviewed=False),
            dict(source_sha256="0" * 64),
            dict(provenance={}),
            dict(backend="automatic"),
            dict(backend="npu"),
            dict(backend="npu", provenance={"image_digest": None}),
        ):
            with self.assertRaises(ValueError):
                delivery.build(
                    self.operator, self.root / "unused", binding=dict(reviewed(b""), **invalid)
                )
        self.assertFalse((self.root / "unused").exists())

    def test_npu_requires_both_validators_before_writing(self):
        # Deliberately skip only the initial schema gate. Neither engine, test
        # nor package invents an image, experiment, commit or device receipt.
        binding = dict(reviewed(b"unit test"), backend="npu")
        incomplete = dict(delivery._binding(reviewed(b"unit test")), backend="npu")
        out = self.root / "must-not-exist"
        with patch.object(delivery, "_binding", return_value=incomplete):
            with self.assertRaisesRegex(ValueError, "both delivery validators"):
                delivery.build(self.operator, out, binding=binding)
            files = delivery._render(binding)
        self.assertFalse(out.exists())
        for failed in ("skill", "repository"):
            checks = {
                name: dict(static_identity_valid=name != failed) for name in ("skill", "repository")
            }
            with self.assertRaisesRegex(ValueError, "both delivery validators"):
                delivery._validate_npu(files, checks)
        with self.assertRaisesRegex(ValueError, "both delivery validators"):
            delivery._validate_npu(files, {})

    def test_external_reviewed_method_and_function(self):
        for owner in (None, "Gate"):
            with self.subTest(owner=owner), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                header = "class Gate:\n    def gate(self, a, b):" if owner else "def gate(a, b):"
                source = (
                    "import torch\n" + header + "\n        return torch.nn.functional.silu(a) * b\n"
                ).encode()
                binding = reviewed(source, owner)
                out = root / "nested" / ".." / "dist"
                with patch.object(delivery, "_probe", side_effect=AssertionError):
                    result = delivery.build(self.operator, out, binding=binding)
                    self.assertEqual(result, delivery.verify(out, binding=binding))
                self.assertEqual(Path(result["package"]).parent, root / "dist")
                self.assertFalse(result["npu_candidate"])
                self.assertFalse(result["activated"] or result["deployment_permitted"])
                with self.assertRaises(ValueError):
                    delivery.verify(out)
                # The test owns this entire source module. verify() never imports it.
                target = root / "test_gate.py"
                target.write_bytes(source)
                env = dict(
                    os.environ,
                    PYTHONPATH=os.pathsep.join((result["package"], str(root))),
                    MST_GATE_PATCH_ENABLE="1",
                )
                expression = "test_gate.Gate()" if owner else "test_gate"
                app = (
                    "import torch, test_gate, mst_switch_patch as patch\n"
                    "with torch.no_grad():\n"
                    "    a = torch.ones(16, 64)\n"
                    f"    model = {expression}\n"
                    "    torch.testing.assert_close(model.gate(a,a), torch.nn.functional.silu(a))\n"
                    "    model.gate(a[:1],a[:1])\n"
                    "    patch.rollback()\n"
                    "    assert not hasattr(model.gate, '__wrapped__')\n"
                )
                cmd = [sys.executable, "-s", "-B", "-c", app]
                run = subprocess.run(cmd, env=env, cwd=root, capture_output=True, timeout=90)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertIn(b"MST_GATE_HOT", run.stderr)
                self.assertIn(b"MST_GATE_FALLBACK", run.stderr)
                self.assertIn(b"MST_GATE_ROLLBACK", run.stderr)
                if owner is None:
                    target.write_bytes(b"open('unexpected', 'w').close()\n")
                    blocked = subprocess.run(
                        cmd, env=env, cwd=root, capture_output=True, timeout=90
                    )
                    self.assertEqual(blocked.returncode, 78, blocked.stderr)
                    self.assertIn(b"MST_GATE_FAILED", blocked.stderr)
                    self.assertFalse((root / "unexpected").exists())


if __name__ == "__main__":
    unittest.main()
