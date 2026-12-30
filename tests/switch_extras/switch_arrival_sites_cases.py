"""Only the separate arrival profiler may offer a native gate for CPU review."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from switch_arrival_path_cases import audit, batch, ROOT
from switch_arrival_site_fixtures import build

with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    import switch_arrival_sites as review
    import switch_joint
    import switch_patch
    from switch_rewrite_host_capture import Recorder
    from switch_rewrite_site_capture import SiteRecorder


class ArrivalSites(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        helper = unittest.TestCase()
        cls.addClassCleanup(helper.doCleanups)
        cls.job, cls.source, cls.catalog = build(helper, cls.root)
        cls.report = audit.replay(cls.job, cls.root, model_source=cls.source)

    def test_only_prefill_of_selected_slot_counts_once_per_rank_call(self):
        report = self.report
        summary = report["site_review"]
        self.assertEqual(report["witness"]["ordinal"], 4)
        self.assertTrue(report["synthetic"] and summary["generation_screen_pass"])
        self.assertEqual(summary["action"], "review_native_cover")
        self.assertFalse(summary["automatic_patch"] or summary["speedup_proven"])
        self.assertFalse(summary["repeated_site_growth"] or report["service_training"])
        self.assertEqual(summary["site_delta_lower_ns"], [-193400] * 3)
        self.assertNotIn("operator", summary)
        for panel in summary["arms"].values():
            self.assertTrue(panel["coverage"]["complete"])
            self.assertEqual(panel["coverage"]["calls"], 120)
            (row,) = panel["sites"]
            self.assertEqual((row["calls"], row["task_segments"], row["ranks"]), (24, 48, 4))
            self.assertEqual(row["phases"], {"prefill": 24})
            self.assertEqual(row["calls_per_round"], [8, 8, 8])
            self.assertEqual(row["removable_lower_ns"], 3 * 1_679_600)
            self.assertAlmostEqual(row["critical_fraction"], 1_679_600 / 1_875_000)
            self.assertAlmostEqual(row["ttft_fraction"], 1_679_600 / 2_000_000)
        for key in ["launch_id", "device_ids", "observed_ns", str(self.source), "sample_id"]:
            self.assertNotIn(key, json.dumps(report))

    def test_real_cpu_observation_agrees_on_signature_only(self):
        import torch

        with patch.object(sys, "path", [str(ROOT), *sys.path]):
            from examples.switch_graph.modeling import GatedBlock

        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.random.default_generator.manual_seed(7)
            with torch.device("cpu"):
                model = GatedBlock().eval()
                x = torch.arange(16 * 8, dtype=torch.float32).reshape(16, 8)
            native = model(x)
            clock = Recorder(0, 1)
            rec = SiteRecorder(clock, enabled=True)
            with clock.span("launch") as launch:
                with rec.observe(launch, model.forward):
                    observed = model(x)
            self.assertTrue(torch.equal(observed, native))
            (event,) = rec.observations()
            (site,) = self.report["site_review"]["arms"]["control"]["sites"]
            for key in review.IDENTITY:
                self.assertEqual(event[key], site[key])
            self.assertEqual(event["shape"], [16, 64])
            self.assertNotIn("device_ids", event)

    def test_catalog_may_reuse_without_generating_a_patch(self):
        cheaper = deepcopy(self.catalog)
        cheaper["options"]["fuse"]["cost"] = 9
        out = self.root / "reuse"
        data = audit.replay(
            self.job, self.root, model_source=self.source, catalog=cheaper, operator_out=out
        )
        selection = data["site_review"]
        self.assertEqual(selection["action"], "review_existing_cover")
        self.assertFalse(out.exists())

    def test_generation_requires_a_pinned_source_and_complete_explicit_options(self):
        for kwargs in [
            {},
            {"model_source": self.source, "catalog": self.catalog},
            {"model_source": self.source, "operator_out": self.root / "never"},
        ]:
            with self.assertRaises(ValueError):
                audit.replay(self.job, self.root, **kwargs)
        model = self.root / "changed.py"
        model.write_bytes(self.source.read_bytes() + b"\nraise RuntimeError()\n")
        with self.assertRaisesRegex(ValueError, "runtime source changed"):
            audit.replay(self.job, self.root, model_source=model)
        with self.assertRaisesRegex(ValueError, "arrival site bundle"):
            switch_joint.operator(
                self.root, {"source": "arrival_msprof"}, self.source, self.catalog
            )

    def test_site_calls_may_not_be_registered_on_the_timing_arm(self):
        job = deepcopy(self.job)
        b = batch(job, source="screen")
        b["site_calls"] = batch(job)["arrival_path"]["site_calls"]
        with self.assertRaisesRegex(ValueError, "separate arrival path"):
            audit.replay(job, self.root, model_source=self.source)
        job = deepcopy(self.job)
        job.pop("site")
        with self.assertRaisesRegex(ValueError, "profile or provenance"):
            audit.replay(job, self.root)

    def test_cli_builds_only_the_existing_cpu_oracle_and_removable_patch(self):
        bundle = self.root / "arrival.json"
        bundle.write_text(json.dumps(self.job), encoding="utf-8")
        out = self.root / "candidate"
        command = [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            str(ROOT / "scripts/switch_loop.py"),
            "joint",
            "arrival-path",
            str(bundle),
            "--exports",
            str(self.root),
            "--model-source",
            str(self.source),
            "--catalog",
            str(self.source.with_name("catalog.json")),
            "--operator-out",
            str(out),
        ]
        run = subprocess.run(command, capture_output=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        result = json.loads(run.stdout)
        self.assertEqual(result["change"], self.report["change"])
        op = result["site_review"]["operator"]
        self.assertEqual(op["action"], "cpu_patch_checked")
        self.assertEqual(op["generation_task"], switch_patch.TASK)
        self.assertTrue(op["oracle"]["intentional_corruption_rejected"])
        delivery = op["patch"]
        self.assertTrue(delivery["activated"] and delivery["rollback"])
        self.assertFalse(delivery["npu_candidate"] or delivery["deployment_permitted"])
        self.assertEqual(delivery["status"], "partial-component")
        self.assertTrue((out / "delivery" / delivery["archive"]).is_file())

    def test_equally_long_parallel_shapes_do_not_receive_pooled_credit(self):
        nodes = [
            dict(id=k, label="silu_mul", kind="compute", start_ns=100, end_ns=1000, deps=[])
            for k in ("a", "b")
        ]
        result = review.paths.analyze(nodes, 1000, labels=["silu_mul"])
        self.assertEqual(result["by_label"]["silu_mul"]["removable_lower_ns"], 900)
        labels = {
            key: review._key(
                dict(line=16, sha256=switch_patch.SOURCE, dtype="float32", shape=[n, 64])
            )
            for key, n in (("a", 16), ("b", 8))
        }
        separated = review._bounds(nodes, labels, result)
        self.assertEqual(len(separated), 2)
        self.assertTrue(all(v["removable_lower_ns"] == 0 for v in separated.values()))
        self.assertIsNone(review._bounds(nodes, {str(i): str(i) for i in range(33)}, result))

    def test_shared_prefill_is_reported_but_not_credited_as_exclusive(self):
        audit_run = audit.Audit(
            self.root, self.job["screen"], 0, site=self.job["site"], model_source=self.source
        )
        audit_run.add(batch(self.job), "treatment", 1)
        samples = audit_run.results["treatment"]
        panel = review._panel(samples, audit._summarize(samples))
        self.assertGreater(panel["sites"][0]["shared_calls"], 0)
        self.assertIn("shared_request_step", panel["blockers"])

    def test_competing_communication_and_already_fused_execution_veto_output(self):
        for mode, reason in (
            ("mixed", "need_single_signature"),
            ("fused", "already_fused_or_mixed"),
            ("optimized", "already_fused_or_mixed"),
            ("masked", "masked_or_uncertain"),
        ):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                job, model, cat = build(self, root, mode=mode)
                out = root / "disabled"
                rep = audit.replay(job, root, model_source=model, catalog=cat, operator_out=out)
                data = rep["site_review"]
                self.assertIn(reason, data["blockers"]["treatment"])
                self.assertFalse(data["generation_screen_pass"] or out.exists())
                if mode == "mixed":
                    sites = data["arms"]["treatment"]["sites"]
                    self.assertEqual({tuple(s["shape"]) for s in sites}, {(8, 64), (16, 64)})
                    self.assertEqual([s["calls"] for s in sites], [12, 12])
                elif mode == "masked":
                    (row,) = data["arms"]["control"]["sites"]
                    self.assertEqual(row["removable_ns"], 0)
                    self.assertGreater(row["upper_ns"], 0)
                elif mode == "optimized":
                    self.assertNotIn("control", data["blockers"])

    def test_every_round_must_show_growth_above_control_slack(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            job, model, _ = build(self, root, mode="growth")
            data = audit.replay(job, root, model_source=model)
            self.assertTrue(data["site_review"]["repeated_site_growth"])
            self.assertEqual(data["site_review"]["site_delta_lower_ns"], [356600] * 3)
            self.assertFalse(data["change"]["causal"] or data["performance_evidence"])
