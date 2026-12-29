"""Generated code and framework checks. No target compiler, device or network access."""

from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_codegen as codegen
    import switch_graph
finally:
    sys.path.pop(0)


class GateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        sample = ROOT / "examples/switch_graph"
        graph = switch_graph.analyze(sample / "modeling.py", sample / "catalog.json")
        (self.task,) = graph["generation_tasks"]
        self.path = self.root / "gate"
        self.manifest = codegen.generate(self.task, self.path)

    def test_isolated_cpu_and_default_off(self):
        receipt = codegen.verify(self.path)
        self.assertEqual(receipt["dispatch"], dict(cpu=1, npu=0, fallback=2))
        self.assertTrue(receipt["rollback"] and receipt["intentional_corruption_rejected"])
        self.assertFalse(receipt["device_compiled"] or receipt["deployment_permitted"])
        self.assertEqual(self.manifest["cannbot"]["status"], "missing_measurements")
        self.assertEqual(self.manifest, codegen.generate(self.task, self.root / "same"))
        with self.assertRaises(FileExistsError):
            codegen.generate(self.task, self.path)

    def test_pytorch_disabled_activation_and_exception_rollback(self):
        x = torch.linspace(-5, 5, 16 * 64, device="cpu").view(16, 64)
        up = x.flip(-1)
        native = torch.nn.functional.silu(x) * up
        with codegen.registered(self.path) as off:
            self.assertTrue(torch.equal(off(x, up), native))
            self.assertEqual(off.stats["cpu"], 0)
        with self.assertRaisesRegex(RuntimeError, "forced"):
            with codegen.registered(self.path, enabled=True) as gate:
                torch.testing.assert_close(gate(x, up), native, rtol=2e-6, atol=2e-6)
                self.assertEqual(gate.stats["cpu"], 1)
                noncontiguous = x.t().contiguous().t()
                self.assertFalse(noncontiguous.is_contiguous())
                for a in (noncontiguous, x.double(), x.clone().requires_grad_()):
                    self.assertTrue(torch.equal(gate(a, up), torch.nn.functional.silu(a) * up))
                self.assertEqual(gate.stats["fallback"], 3)
                raise RuntimeError("forced")
        self.assertIsNone(gate.op)
        self.assertTrue(torch.equal(gate(x, up), native))
        with codegen.registered(self.path, enabled=True) as second:
            second(x, up)
            self.assertEqual(second.stats["cpu"], 1)

    def test_tail_and_narrow_types(self):
        for dtype, tol in [("float16", 0.002), ("bfloat16", 0.016)]:
            p = self.root / dtype
            codegen.generate(dict(self.task, dtype=dtype, shape=[16, 65]), p)
            x = torch.linspace(-8, 8, 1040, device="cpu").reshape(16, 65).to(getattr(torch, dtype))
            with codegen.registered(p, enabled=True) as gate:
                ref = (torch.nn.functional.silu(x.double()) * x.double()).to(x.dtype)
                torch.testing.assert_close(gate(x, x), ref, rtol=tol, atol=tol)
                self.assertEqual(gate.stats["cpu"], 1)

    def test_numeric_domain_and_lazy_sign(self):
        x = torch.ones(16, 64, dtype=torch.float32, device="cpu")
        with codegen.registered(self.path, enabled=True) as gate:
            lazy = torch._neg_view(x)
            self.assertTrue(lazy.is_contiguous() and lazy.is_neg())
            self.assertTrue(torch.equal(gate(lazy, x), torch.nn.functional.silu(lazy) * x))
            self.assertEqual(gate.stats["fallback"], 1)
            for a, b in ((float("nan"), 1.0), (1.0, float("inf")), (-90.0, 1.0e38), (1.0, 1.0e35)):
                with self.assertRaisesRegex((torch.jit.Error, ValueError), "finite gate domain"):
                    gate(x * a, x * b)
            self.assertEqual(gate.stats["cpu"], 0)
            self.assertTrue(torch.isfinite(gate(-80 * x, 1.0e30 * x)).all())
        raw = (self.path / "kernel.py").read_text()
        self.assertIn("tuple(gate.shape) not in ((16, 64),", raw)
        self.assertIn("gate.is_neg() or up.is_neg()", raw)

    def test_reject_arbitrary_code_even_with_rehashed_manifest(self):
        body = b"raise AssertionError('untrusted')"
        (self.path / "adapter.py").write_bytes(body)
        self.manifest["files"]["adapter.py"] = sha256(body).hexdigest()
        (self.path / "manifest.json").write_bytes(codegen._json(self.manifest))
        with self.assertRaisesRegex(ValueError, "trusted generator"):
            with codegen.registered(self.path, enabled=True):
                self.fail("loaded untrusted adapter")
        for patch in (
            dict(kind="MegaGDN"),
            dict(extra="import"),
            dict(shape=[True, 16]),
            dict(shape=[4194305]),
            dict(node="n1; exit()"),
            dict(dtype="float64"),
        ):
            with self.assertRaises(ValueError):
                codegen.generate(dict(self.task, **patch), self.root / "invalid")
        self.assertFalse((self.root / "invalid").exists())

    def test_real_score_checker_static_domain_only(self):
        # Synthetic anchors for a negative control of the parser, no execution report.
        cfg = json.loads((self.path / "cases.json").read_text())
        campaign = self.root / "fixture.json"
        campaign.write_text(
            json.dumps(
                dict(
                    operator=cfg["operator"],
                    cases=[
                        dict(case_id=c["case_id"], baseline_us=10, target_us=4)
                        for c in cfg["cases"]
                    ],
                )
            )
        )
        static = codegen.score_inputs(self.path, campaign, "3ed2864")
        self.assertTrue(static["missing_report"])
        self.assertFalse(static["campaign_validated"] or static["deployment_permitted"])
        self.assertEqual(len(static["check"]["cases"]), len(cfg["cases"]))
        with self.assertRaisesRegex(ValueError, "failed"):
            codegen.score_inputs(self.path, self.path / "cases.json", "3ed2864")
        with self.assertRaisesRegex(ValueError, "revision"):
            codegen.score_inputs(self.path, campaign, "unverified")


if __name__ == "__main__":
    unittest.main()
