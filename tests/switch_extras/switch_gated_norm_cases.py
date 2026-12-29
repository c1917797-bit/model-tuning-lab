"""Local Qwen3Next CPU tests. No pretrained checkpoint or device is needed."""

from copy import deepcopy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_codegen as codegen
    import switch_gated_norm as norm
    import switch_graph as graph
    import switch_patch as delivery
    from switch_trial import digest
finally:
    sys.path.pop(0)


def task(rows=20, dtype="float32"):
    return dict(
        kind=norm.KIND,
        node="n2",
        shape=[rows, 128],
        dtype=dtype,
        graph_sha256=digest(["test", rows, dtype]),
        source_sha256=norm.SOURCE,
        eps=1e-6,
    )


class NormDomain(unittest.TestCase):
    def test_strict_generator_boundary(self):
        for change in (
            dict(eps=1e-5),
            dict(dtype="float16"),
            dict(shape=[0, 128]),
            dict(shape=[4097, 128]),
            dict(shape=[True, 128]),
            dict(shape=[20, 64]),
            dict(shape=[2, 10, 128]),
            dict(source_sha256=digest("wrong source")),
            dict(node="n1"),
            dict(extra="code"),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                codegen._render(dict(task(), **change))
        with self.assertRaises(ValueError):
            graph.check_rms_norm_gated_site("return fake_norm(x, gate)", 81)

    def test_regeneration_rejects_tampering_even_after_manifest_update(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "generated"
            manifest = codegen.generate(task(), path)
            self.assertFalse(manifest["enabled_by_default"])
            with self.assertRaisesRegex(ValueError, "CPU-only"):
                codegen.score_inputs(path, None, "3ed2864")
            adapter = path / "adapter.py"
            adapter.write_bytes(adapter.read_bytes() + b"\nraise RuntimeError('untrusted')\n")
            manifest["files"]["adapter.py"] = hashlib.sha256(adapter.read_bytes()).hexdigest()
            (path / "manifest.json").write_bytes(codegen._json(manifest))
            with self.assertRaisesRegex(ValueError, "trusted generator"):
                codegen.verify(path)


class InstalledNorm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            version = importlib.metadata.version("transformers")
            import torch
        except (importlib.metadata.PackageNotFoundError, ImportError) as exc:
            raise unittest.SkipTest("requires local CPU torch and transformers") from exc
        if version != norm.VERSION:
            raise unittest.SkipTest("unreviewed transformers revision")
        with patch.dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"):
            from transformers.models.qwen3_next import modeling_qwen3_next as source
        cls.path = Path(source.__file__)
        cls.cls = source.Qwen3NextRMSNormGated
        cls.torch = torch

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = self.root / "config.json"
        self.cfg.write_text(json.dumps(dict(rms_norm_eps=1e-6, linear_value_head_dim=128)))

    def catalog(self, rows=20, dtype="float32"):
        return dict(
            class_name=norm.OWNER,
            dtype=dtype,
            source_sha256=norm.SOURCE,
            config_sha256=graph._read(self.cfg)[1],
            inputs=dict(hidden_states=[rows, 128], gate=[rows, 128]),
            reviewed=True,
            cost_unit="hours",
            evidence="isolated CPU test",
            options={
                "norm": dict(
                    mode="new", cost=1, implementation=norm.KIND, pattern=graph.gated_norm_pattern()
                )
            },
            interactions=[],
        )

    def generate(self, rows=20, dtype="float32"):
        result = graph.analyze(self.path, self.catalog(rows, dtype), config_path=self.cfg)
        (chosen,) = result["generation_tasks"]
        package = self.root / (str(rows) + dtype)
        codegen.generate(chosen, package)
        return chosen, package

    def test_whole_class_site_and_reuse_before_generation(self):
        graph.check_rms_norm_gated_site(graph._read(self.path)[0], 81)
        for text, line in (
            (graph._read(self.path)[0], 80),
            (graph._read(self.path)[0].replace("keepdim=True", "keepdim=False"), 81),
        ):
            with self.assertRaises(ValueError):
                graph.check_rms_norm_gated_site(text, line)
        catalog = self.catalog()
        catalog["options"]["original"] = dict(catalog["options"]["norm"], mode="reuse", cost=0)
        result = graph.analyze(self.path, catalog, config_path=self.cfg)
        self.assertEqual(result["generation_tasks"], [])
        self.assertEqual(result["plan"]["selected"], ["original@n2"])
        mismatched = self.catalog()
        mismatched["inputs"]["gate"][0] += 1
        with self.assertRaises(ValueError):
            graph.analyze(self.path, mismatched, config_path=self.cfg)
        mismatched = self.catalog()
        mismatched["options"]["norm"]["pattern"][1][1] = "$gate"
        mismatched["options"]["norm"]["pattern"][2][1] = "$hidden_states"
        with self.assertRaisesRegex(ValueError, "boundary"):
            graph.analyze(self.path, mismatched, config_path=self.cfg)

    def test_installed_reference_detects_wrong_order_and_bf16_rounding(self):
        torch = self.torch
        with torch.no_grad():
            for dtype in (torch.float32, torch.bfloat16):
                gen = torch.Generator(device="cpu").manual_seed(7)
                x = torch.randn(20, 128, generator=gen).to(dtype)
                z = torch.randn(20, 256, generator=gen).to(dtype)[:, ::2]
                model = self.cls(128).to(dtype).eval()
                model.weight.copy_(torch.randn(128, generator=gen))
                native = model(x, z)
                silu = torch.nn.functional.silu(z.float())
                wrong = torch.rms_norm(x.float() * silu, [128], model.weight.float(), 1e-6)
                self.assertGreater((native - wrong.to(dtype)).abs().max().item(), 1)
                if dtype == torch.bfloat16:
                    late = (
                        model.weight.float() * torch.rms_norm(x.float(), [128], None, 1e-6) * silu
                    ).to(dtype)
                    self.assertFalse(torch.equal(native, late))
                _, generated = self.generate(dtype=str(dtype).split(".")[-1])
                check = codegen.verify(generated)
                self.assertTrue(check["intentional_corruption_rejected"] and check["rollback"])
                with codegen.registered(generated, enabled=True) as op:
                    result = op(x, z, model.weight.detach())
                    self.assertTrue(torch.equal(result, native))
                    self.assertEqual(op.stats["cpu"], 1)

    def test_multiple_shapes_fallback_and_exception_restore_instance(self):
        torch = self.torch
        paths = [self.generate(n)[1] for n in (20, 4)]
        model = self.cls(128).eval()
        owner = type(model).forward
        with delivery.applied_norm(model, paths) as disabled:
            self.assertNotIn("forward", vars(model))
            self.assertEqual(disabled.stats["cpu"], 0)
        with self.assertRaisesRegex(RuntimeError, "simulated"):
            with delivery.applied_norm(model, paths, enabled=True) as active:
                self.assertIs(type(model).forward, owner)
                with torch.no_grad():
                    for n in (20, 4, 3):
                        x, z = torch.ones(n, 128), torch.ones(n, 256)[:, ::2]
                        self.assertTrue(torch.equal(model(x, z), owner(model, x, z)))
                    model.variance_epsilon = 1e-5
                    model(x[:1].expand(4, 128), z[:1].expand(4, 128))
                    model.variance_epsilon = 1e-6
                model(torch.ones(4, 128), torch.ones(4, 128)).sum().backward()
                self.assertIsNotNone(model.weight.grad)
                self.assertEqual(active.stats, dict(cpu=2, npu=0, fallback=3))
                self.assertEqual(active.hits, {"20x128": 1, "4x128": 1})
                raise RuntimeError("simulated failure")
        self.assertTrue(active.restored)
        self.assertNotIn("forward", vars(model))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            with delivery.applied_norm(model, paths * 2, enabled=True):
                self.fail("duplicate package accepted")

    def test_combined_archive_checks_both_signatures_in_same_process(self):
        primary, package = self.generate()
        decode, decode_dir = self.generate(4)
        binding = dict(
            task=primary,
            decode_task=decode,
            module=norm.MODULE,
            owner=norm.OWNER,
            entry="forward",
            reviewed=True,
            review_sha256=digest("review"),
            source_sha256=norm.SOURCE,
            backend="cpu",
        )
        dest = self.root / "combined"
        for change in (
            dict(dtype="bfloat16"),
            dict(eps=1e-5),
            dict(source_sha256=digest("other")),
            dict(shape=primary["shape"]),
            dict(graph_sha256=primary["graph_sha256"]),
        ):
            with self.assertRaisesRegex(ValueError, "compatible"):
                delivery._render(dict(binding, decode_task=dict(decode, **change)))
        for wrong in (None, package):
            with self.assertRaisesRegex(ValueError, "decode"):
                delivery.build(package, dest, binding=binding, decode_dir=wrong)
            self.assertFalse(dest.exists())
        report = delivery.build(package, dest, binding=binding, decode_dir=decode_dir)
        self.assertEqual(len(list(dest.glob("*.zip"))), 1)
        self.assertEqual(
            report["decode_operator_sha256"],
            delivery._sha((decode_dir / "manifest.json").read_bytes()),
        )
        enabled = report["probes"]["enabled"]
        self.assertEqual(enabled["max_error"], 0)
        self.assertEqual(enabled["hits"], {"20x128": 1, "4x128": 1})
        self.assertEqual(len(enabled["events"]), 4)
        self.assertEqual(enabled["events"][-1]["stats"], dict(cpu=2, npu=0, fallback=2))
        for mode in ("disabled", "uninstalled"):
            self.assertFalse(report["probes"][mode]["events"])
        (Path(report["package"]) / "decode_operator/adapter.py").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "differs"):
            delivery.verify(dest, binding=binding)

    def test_reviewed_cpu_delivery_restart_and_byte_identity(self):
        chosen, package = self.generate()
        binding = dict(
            task=chosen,
            module=norm.MODULE,
            owner=norm.OWNER,
            entry="forward",
            reviewed=True,
            review_sha256=digest("review"),
            source_sha256=norm.SOURCE,
            backend="cpu",
        )
        for change in (dict(backend="npu"), dict(owner="Other"), dict(source_sha256=digest("x"))):
            with self.assertRaises(ValueError):
                delivery._render(dict(binding, **change))
        dest = self.root / "delivery"
        report = delivery.build(package, dest, binding=deepcopy(binding))
        self.assertFalse(report["deployment_permitted"] or report["npu_candidate"])
        self.assertTrue(report["activated"] and report["rollback"])
        self.assertEqual(report["probes"]["enabled"]["max_error"], 0)
        for mode in ("disabled", "uninstalled"):
            self.assertFalse(report["probes"][mode]["events"])
        Path(report["archive"]).write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "archive"):
            delivery.verify(dest, binding=binding)
