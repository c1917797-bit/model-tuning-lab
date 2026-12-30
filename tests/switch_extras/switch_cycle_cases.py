"""Exercise measured CPU generation and isolate deterministic routing with controlled timings."""

import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import switch_pair_auto_cases as fx


class Cycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t = tempfile.TemporaryDirectory()
        cls.addClassCleanup(t.cleanup)
        cls.root = Path(t.name)
        path = patch.object(sys, "path", [fx.fx.SCRIPTS, *sys.path])
        path.start()
        cls.addClassCleanup(path.stop)
        import switch_cycle as c

        cls.c = c
        cls.models = [cls.root / str(i) for i in range(3)]
        for i, p in enumerate(cls.models):
            fx.scripted(p, i + 1)
        cls.labels = cls.root / "labels.jsonl"
        cls.labels.write_text(
            json.dumps(dict(question="Give the first capital letter.", answer="A")) + "\n"
        )
        cls.inputs = {}
        for i in (0, 1):
            values = cls.models[i : i + 2]
            cls.inputs[tuple(values)] = c.app._prepare(dict(zip(("source", "target"), values)))

    def setUp(self):
        cache = patch.object(
            self.c.app, "_prepare", side_effect=lambda roots: self.inputs[tuple(roots.values())]
        )
        cache.start()
        self.addCleanup(cache.stop)
        self.base = self.root / self._testMethodName

    def execute(self, i=0, **opts):
        return self.c.run(*self.models[i : i + 2], self.base, labels=self.labels, threads=2, **opts)

    def test_real_cpu_and_no_implicit_business_execution(self):
        from switch_cycle import app

        with patch.object(app.cpu, "open_model", side_effect=AssertionError):
            plan = self.execute(plan_only=True)
            self.assertEqual(plan["action"], "ready_for_local_diagnostic")
            with self.assertRaises(ValueError):
                self.execute(business=True)
        result = self.execute()
        step = result["rounds"][0]
        self.assertIn(result["action"], ("retain_native", "cpu_candidate_only"))
        self.assertTrue(step["diagnosis"])
        self.assertEqual(step["fresh_forwards"], 24)
        self.assertFalse(result["device_requested"] or result["deployment_permitted"])
        self.assertFalse(step["business_measured"])

    def test_new_weight_history_rollback_archive_and_tamper(self):
        app = self.c.app
        original = app.cpu.Runner.measure

        def timing(runner, cfg, prompt):
            # Real logits and quality. Controlled measurements force a promotion path.
            value = original(runner, cfg, prompt)
            patched = "forward" in vars(runner.model)
            cost = 700 if patched and cfg["threads"] == 2 else (1200 if patched else 1000)
            value.update(latency_ns=cost, profile_ns=dict(lm_head=100, mlp=200))
            return value

        with patch.object(app.cpu.Runner, "measure", timing):
            a = self.execute()
            b = self.execute(1)
        self.assertEqual(a["rounds"][0]["transfer_observations"], 0)
        self.assertEqual(b["rounds"][0]["transfer_observations"], 3)
        self.assertEqual(b["rounds"][0]["prior_observations"], 0)
        self.assertEqual(b["rounds"][0]["diagnosis"][0]["transfer_check"]["sources"], 1)
        self.assertTrue(b["rounds"][0]["patch_proof"]["rollback"])
        dest = self.base / b["rounds"][0]["context_sha256"]
        package = dest / "delivery" / b["delivery"]["archive"]
        self.assertEqual(
            hashlib.sha256(package.read_bytes()).hexdigest(), b["delivery"]["archive_sha256"]
        )
        with zipfile.ZipFile(package) as z:
            self.assertEqual(len(z.namelist()), 3)
            manifest = json.loads(z.read("switch_cpu_projection/MANIFEST.json"))
            self.assertFalse(manifest["enabled"] or manifest["npu_candidate"])
        p = dest / "00000000.json"
        saved = json.loads(p.read_bytes())
        pair, _, audits, _, identities = self.inputs[tuple(self.models[1:])]
        backend = saved["record"]["context"]["backend"]
        with patch.object(sys, "path", [str(package), *sys.path]):
            self.assertNotIn("switch_cpu_projection", sys.modules)
            addon = importlib.import_module("switch_cpu_projection")
            self.addCleanup(sys.modules.pop, "switch_cpu_projection", None)
            self.assertIn(str(package), addon.__file__)
            with app.cpu.open_model(
                self.models[2],
                pair["manifests"]["target"],
                audits["target"],
                backend,
                identities["target"],
            ) as runner:
                plain = runner.model.forward

                def output():
                    (row,) = runner.generate(["A"], 2)
                    return row["text"], row["token_count"], row["stop"]

                before = output()
                with addon.apply(
                    runner.model, manifest, expected=b["delivery"]["manifest_sha256"], enabled=True
                ) as proof:
                    self.assertEqual(output(), before)
                self.assertGreater(proof["calls"], 0)
                self.assertTrue(proof["rollback"])
                self.assertEqual(plain, runner.model.forward)
                self.assertEqual(output(), before)
        saved["record"]["confirmation"]["proof"]["rollback"] = False
        saved["sha256"] = app.digest(saved["record"])
        p.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, "rollback"):
            self.c.review.review(dest)

    def test_disabled_and_exceptional_rollback(self):
        from switch_cycle_patch import apply, manifest
        from switch_auto_stream import Model
        import torch

        root = self.models[0]
        model = Model(root, self.c.app.checkpoint.inventory(root))
        model.metadata = {"weights_sha256": "a" * 64}
        old = model.forward
        n = torch.get_num_threads()
        spec = manifest(model, dict(optimized=True, threads=1))
        with apply(model, spec):
            self.assertEqual(model.forward, old)
        with self.assertRaises(ValueError):
            with apply(model, spec, expected="b" * 64, enabled=True):
                self.fail()
        with self.assertRaises(InterruptedError):
            with apply(model, spec, expected=self.c.digest(spec), enabled=True) as proof:
                self.assertNotEqual(model.forward, old)
                raise InterruptedError
        self.assertTrue(proof["rollback"])
        self.assertEqual(model.forward, old)
        self.assertEqual(torch.get_num_threads(), n)

    def test_transfer_changes_acquisition_but_cannot_grant_a_win(self):
        from switch_cycle_memory import adjust
        from switch_auto_tune import optimize

        a, b = [dict(threads=1, optimized=opt) for opt in (True, False)]
        control = dict(threads=2, optimized=True)
        rows = [
            dict(config=c, gain=g, share=0.2, dispersion=0.05)
            for c, g in ((a, -0.3), (b, 0.3), (control, 0.0))
        ]
        scores = [dict(config=c, one=0.4, two=0.5, prior=0.0) for c in (a, b)]
        now = [dict(config=control, profiles=dict(native=dict(shares=dict(lm_head=0.2))), gain=0.0)]
        self.assertEqual(adjust(scores, rows, now, [])[0]["config"], b)
        result = optimize(
            lambda cfg: dict(latency_ns=100, profile_ns={"lm_head": 20}, answers_sha256="b" * 64),
            max_threads=2,
            neighbors=rows,
        )
        self.assertEqual(result["action"], "retain_native")
        self.assertFalse(result["performance_pass"])
