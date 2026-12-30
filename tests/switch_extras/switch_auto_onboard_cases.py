"""Two-directory local jobs, identity boundaries and configuration-only counterexamples."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import switch_checkpoint_cases as tiny
from switch_large_layout_cases import fixture

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_auto_onboard as auto
    import switch_large_layout as layout
    import switch_large_search as capacity
    import switch_pair_intake as intake
    import switch_transition as transition
    from switch_trial import digest


def inputs(old, new):
    pair = intake.intake(old, new)
    layouts = dict(source=layout.inspect(old), target=layout.inspect(new))
    screen = capacity.search(
        None,
        pair["architectures"]["target"],
        layouts["target"],
        pair.get("manifests", {}).get("target"),
    )
    return pair, layouts, screen


class Onboard(unittest.TestCase):
    def setUp(self):
        tiny_model = tiny.CheckpointTests()
        self.addCleanup(tiny_model.doCleanups)
        tiny_model.setUp()
        self.small = tiny_model
        self.old, self.new = tiny_model.src, tiny_model.dst

    def test_scanned_contents_bind_all_arms_without_release_labels(self):
        with (self.new / "model.safetensors").open("r+b") as f:
            f.seek(-4, 2)
            f.write(bytes([0, 0, 128, 63]))
        params = inputs(self.old, self.new)
        original = deepcopy(params)
        job = auto.build(*params)
        self.assertEqual(params, original)
        self.assertEqual(job["status"], "ready_for_local_diagnostic")
        self.assertEqual(job["cover"]["cost"], 0)
        self.assertFalse(
            job["reviewed"] or job["catalog"]["reviewed"] or job["deployment_permitted"]
        )
        self.assertIn("release_provenance", job["review_required"])
        self.assertEqual(json.loads(json.dumps(job)), job)
        arms = job["arms"]
        self.assertNotEqual(arms["new_native"]["model_sha256"], arms["old_native"]["model_sha256"])
        self.assertEqual(arms["new_native"]["model_sha256"], arms["new_optimized"]["model_sha256"])
        self.assertNotEqual(
            arms["new_native"]["settings_sha256"], arms["new_optimized"]["settings_sha256"]
        )
        for name, arm in arms.items():
            self.assertEqual(arm["device"], "cpu")
            self.assertIs(arm["optimized"], name == "new_optimized")
            manifest = params[0]["manifests"][arm["side"]]
            self.assertEqual(arm["model_sha256"], manifest["weights_sha256"])
            self.assertEqual(arm["tokenizer_sha256"], manifest["tokenizer_bundle_sha256"])
            self.assertEqual(
                job["cases"][auto.ARMS[name]]["checkpoint"]["manifest_sha256"], digest(manifest)
            )
        self.old.rename(self.old.parent / "Qwen4-27B")
        old = self.old.parent / "Qwen4-27B"
        self.assertEqual(auto.build(*inputs(old, self.new)), job)
        self.assertEqual(
            transition.assess(job["cases"]["new"], old, self.new, job["catalog"])["action"],
            "reject",
        )

    def test_old_identity_changes_when_only_tokenization_changes(self):
        before = auto.build(*inputs(self.old, self.new))
        self.small.tokens(self.old, 3)
        after = auto.build(*inputs(self.old, self.new))
        self.assertEqual(before["cases"]["new"], after["cases"]["new"])
        self.assertNotEqual(
            before["cases"]["old"]["checkpoint"], after["cases"]["old"]["checkpoint"]
        )
        self.assertIn("tokenizer_transfer", after["review_required"])

    def test_incomplete_or_unrelated_inputs(self):
        args = inputs(self.old, self.new)
        for action in ("manifest", "config", "search", "dataset", "changed"):
            pair, layouts, screen = deepcopy(args)
            if action == "manifest":
                pair["manifests"].pop("source")
            elif action == "config":
                layouts["target"]["config_sha256"] = digest("different")
            elif action == "search":
                screen.update(config_sha256=digest("different"))
            elif action == "dataset":
                pair["fixed_batch_benchmark"]["rows"] = 320
            else:
                pair["changed"] = ["graph"]
            with self.subTest(action=action), self.assertRaises(ValueError):
                auto.build(pair, layouts, screen)
        with self.assertRaises(ValueError):
            auto.build(
                *args, transition=dict(action="review_integration", source_sha256=digest("other"))
            )
        self.assertEqual(
            auto.build(*args, transition=dict(action="reject"))["status"], "review_transition"
        )

    def test_inferred_shapes_and_template_names_are_never_real_weight_pins(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "source.json", Path(tmp) / "target.json"
            tiny.write(src, fixture())
            tiny.write(dst, dict(fixture(), transformers_version="changed"))
            args = inputs(src, dst)
            job = auto.build(*args)
            self.assertEqual(job["status"], "need_checkpoints")
            self.assertNotIn("checkpoints_sha256", job["catalog"])
            self.assertEqual(job["cover"]["unit"], "interfaces")
            self.assertEqual(job["cover"]["cost"], 2)
            self.assertEqual(set(job["cover"]["changed"]), {"model", "graph"})
            self.assertTrue(all(arm["model_sha256"] is None for arm in job["arms"].values()))
            for case in job["cases"].values():
                self.assertIsNone(case["checkpoint"])
                self.assertEqual(case["model"]["estimated_parameters"], 27781427952)
                self.assertNotIn("weight_index_sha256", case["model"])
            self.assertTrue(job["capacity"]["candidate_count"])
            self.assertIsNone(job["capacity"]["selected"])
            self.assertNotIn("Qwen3.8-27B", json.dumps(job))
            # Rebind the cost test to these two fixture configs only.
            local = Path(tmp) / "local.json"
            costs = json.loads(auto.CATALOG.read_bytes())
            for key, arch in args[0]["architectures"].items():
                costs[key + "_sha256"] = arch["sha256"]
            tiny.write(local, costs)
            with patch.object(auto, "CATALOG", local):
                reviewed = auto.build(*args)
                backwards = auto.build(*inputs(dst, src))
            self.assertEqual(reviewed["cover"]["unit"], "hours")
            self.assertEqual(reviewed["cover"]["cost"], 1.6)
            self.assertEqual(reviewed["cover"]["verify"], ["verify-runtime"])
            self.assertEqual(reviewed["cover"]["excluded"]["full-reuse"], ["graph", "model"])
            self.assertFalse(reviewed["catalog"]["reviewed"])
            self.assertEqual(backwards["cover"]["unit"], "interfaces")
