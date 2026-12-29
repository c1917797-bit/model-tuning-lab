"""Fixture-only counterexamples for the transition decision, no device access."""

from copy import deepcopy
import json
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    from switch_arch import inspect_config
    from switch_transition import assess
    from switch_trial import digest
finally:
    sys.path.pop(0)


class TransitionTests(unittest.TestCase):
    def test_satisfied_model_switch_skips_profile_and_patch(self):
        root = self.source.parent
        for key, data in (
            ("case", self.case),
            ("implementations", self.catalog),
            ("baseline", self.record),
        ):
            (root / (key + ".json")).write_text(json.dumps(data), encoding="utf-8")
        # A missing profile must never be touched when the existing implementation meets the goals.
        cmd = [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            "scripts/switch_loop.py",
            "joint",
            "plan",
            root / "case.json",
            root / "no-profile",
            "--source-config",
            self.source,
            "--target-config",
            self.target,
            "--implementations",
            root / "implementations.json",
            "--baseline-evidence",
            root / "baseline.json",
        ]
        for flag in ("--out", "--replay"):
            result = subprocess.run(
                [*cmd, flag, root / "result"],
                cwd=ROOT,
                capture_output=True,
                encoding="utf-8",
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["action"], "keep_baseline")
        self.assertFalse((root / "result" / "delivery").exists())

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "old.json"
        self.target = Path(tmp.name) / "new.json"
        config = dict(
            model_type="qwen3",
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=32,
        )
        for path in (self.source, self.target):
            path.write_text(json.dumps(config), encoding="utf-8")
        dst = inspect_config(self.target)
        self.catalog = dict(
            source_sha256=dst["sha256"],
            target_sha256=dst["sha256"],
            evidence="fixture",
            reviewed=True,
            cost_unit="hours",
            interactions=[],
            options=dict(
                existing=dict(mode="reuse", covers=dst["nodes"], cost=0),
                other=dict(mode="new", covers=dst["nodes"], cost=5),
            ),
        )
        self.case = json.loads((ROOT / "configs/switch_joint.json").read_text(encoding="utf-8"))
        self.case["model"].update(
            config_sha256=dst["sha256"],
            architecture=dst["model_type"],
            name="unit-test",
            structure=dst["features"],
        )
        keys = [digest(w) for w in self.case["workloads"]]
        self.case["baseline_goals"] = [
            dict(workload_sha256=k, max_ttft_ms=10, max_tpot_ms=5, min_throughput_tps=100)
            for k in keys
        ]
        self.record = dict(
            schema="switch-baseline/v2",
            admission_sha256=self.route()["admission_sha256"],
            scope="service",
            reviewed=True,
            comparable=True,
            case_sha256=digest(self.case),
            review_sha256=digest("review"),
            runtime_sha256=digest("runtime"),
            cells=[
                dict(
                    workload_sha256=k,
                    evidence_sha256=digest([k]),
                    quality_pass=True,
                    ttft_ms=10,
                    tpot_ms=5,
                    throughput_tps=100,
                )
                for k in keys
            ],
        )

    def route(self, record=None):
        result = assess(self.case, self.source, self.target, self.catalog, record)
        for key in ("deployment_permitted", "device_requested", "operator_change_authorized"):
            self.assertFalse(result[key])
        return result

    def test_select_reuse_and_stop_at_slo(self):
        result = self.route(self.record)
        self.assertEqual(result["action"], "keep_baseline")
        self.assertEqual([x["name"] for x in result["selected"]], ["existing"])
        self.assertEqual(result["integration_gaps"], [])
        self.assertEqual(self.route()["action"], "profile_and_tune")
        self.assertTrue(self.route()["diagnostic_only"])

    def test_baseline_cannot_approve_a_different_cover(self):
        self.assertEqual(self.route(self.record)["action"], "keep_baseline")
        opts = self.catalog["options"]
        opts["other-runtime"] = opts.pop("existing")
        self.assertEqual(self.route(self.record)["action"], "reject")

    def test_serializing_the_implementation_map_cannot_change_the_selected_order(self):
        opts = self.catalog["options"]
        opts["a"] = dict(mode="adapt", covers=[opts["existing"]["covers"].pop()], cost=0)
        first = self.route()
        self.assertEqual(first["action"], "review_integration")
        self.catalog = json.loads(json.dumps(self.catalog, sort_keys=True))
        after = self.route()
        self.assertEqual(first["catalog_sha256"], after["catalog_sha256"])
        self.assertEqual(first["request_sha256"], after["request_sha256"])

    def test_reuse_rejects_infeasible_target_topology(self):
        self.case["hardware"].update(devices=1, tp_group_size=1)
        result = self.route()
        self.assertEqual(result["action"], "reject")
        self.assertIn("infeasible", result["reason"])

    def test_pending_decision_pins_case_and_selected_implementation(self):
        self.catalog["options"]["existing"]["mode"] = "adapt"
        first = self.route()
        self.assertEqual(first["action"], "review_integration")
        self.case["hardware"]["devices"] *= 2
        self.case["model"]["weight_index_sha256"] = digest("other weights")
        self.assertNotEqual(first, self.route())
        self.assertEqual(first["integration_request"]["selected"], first["selected"])

    def test_metadata_only_change_still_needs_reviewed_bytes(self):
        config = json.loads(self.target.read_text())
        config.update(_name_or_path="relocated")
        self.target.write_text(json.dumps(config), encoding="utf-8")
        raw_id = inspect_config(self.target)["sha256"]
        self.assertNotEqual(raw_id, self.catalog["source_sha256"])
        self.assertEqual(self.route()["action"], "reject")
        self.catalog["target_sha256"] = raw_id
        self.assertEqual(self.route()["action"], "reject")
        self.case["model"]["config_sha256"] = raw_id
        self.assertEqual(self.route(self.record)["action"], "reject")
        self.record["case_sha256"] = digest(self.case)
        self.record["admission_sha256"] = self.route()["admission_sha256"]
        route = self.route(self.record)
        self.assertEqual(route["action"], "keep_baseline")
        self.assertEqual(route["changed"], [])
        self.assertEqual(route["cost_hours"], 0)
        self.assertNotEqual(route["source_sha256"], route["target_sha256"])

    def test_nested_config_metadata_does_not_hide_unreviewed_fields(self):
        config = json.loads(self.target.read_text())
        self.source.write_text(json.dumps(dict(model_type="qwen3", text_config=config)))
        self.catalog["source_sha256"] = inspect_config(self.source)["sha256"]
        for extra, expected in [
            ({"_name_or_path": "new/path"}, "profile_and_tune"),
            ({"transformers_version": "4.52.0"}, "review_integration"),
            ({"vendor_flag": "new"}, "review_integration"),
            ({"_name_or_path": {"new": True}}, "review_integration"),
            ({"vendor": {"_name_or_path": "secret"}}, "review_integration"),
            ({"rope_theta": 10000}, "review_integration"),
        ]:
            with self.subTest(extra=extra):
                text = dict(config, **extra)
                self.target.write_text(json.dumps(dict(model_type="qwen3", text_config=text)))
                sha = inspect_config(self.target)["sha256"]
                self.catalog["target_sha256"] = self.case["model"]["config_sha256"] = sha
                self.assertEqual(self.route()["action"], expected)

    def test_each_workload_matters_quality_first(self):
        for field, value in [("tpot_ms", 5.01), ("ttft_ms", 11), ("throughput_tps", 99)]:
            data = deepcopy(self.record)
            data["cells"][-1][field] = value
            result = self.route(data)
            self.assertEqual(result["action"], "profile_and_tune")
            self.assertFalse(result["diagnostic_only"])
            self.assertEqual(result["missed_goals"][0]["metric"], field)
            data["cells"][0]["quality_pass"] = False
            self.assertEqual(self.route(data)["action"], "review_quality")

    def test_config_interface_and_new_component_are_not_kernels(self):
        c = json.loads(self.source.read_text())
        self.source.write_text(json.dumps(dict(c, hidden_size=256)))
        self.catalog["source_sha256"] = inspect_config(self.source)["sha256"]
        for mode, kind, expected in [
            ("adapt", "configuration", "configuration"),
            ("adapt", None, "interface"),
            ("new", None, "component_review"),
            ("new", "operator", "operator_review"),
        ]:
            self.catalog["options"]["other"].update(mode=mode, kind=kind)
            result = self.route(self.record)
            self.assertIn("existing", result["excluded"])
            self.assertEqual(result["action"], "review_integration")
            self.assertEqual(result["selected"][0]["route"], expected)

    def test_reject_stale_target_and_infeasible_cover(self):
        self.catalog["reviewed"] = False
        self.assertEqual(self.route()["action"], "reject")
        self.catalog["reviewed"] = True
        for k, v in (
            ("architecture", "unknown"),
            ("config_sha256", digest("x")),
            ("structure", {}),
        ):
            before = self.case["model"][k]
            self.case["model"][k] = v
            self.assertEqual(self.route()["action"], "reject")
            self.case["model"][k] = before
        opts = self.catalog["options"]
        opts["other"]["covers"] = [opts["existing"]["covers"].pop()]
        self.catalog["interactions"] = [["existing", "other", None]]
        self.assertEqual(self.route()["action"], "reject")

    def test_reject_changed_case_incomplete_or_unreviewed_evidence(self):
        for key, value in (
            ("comparable", False),
            ("reviewed", 1),
            ("synthetic", True),
            ("case_sha256", digest("other")),
            ("scope", "offline"),
            ("cells", self.record["cells"][:-1]),
            ("cells", self.record["cells"][::-1]),
        ):
            self.assertEqual(self.route(dict(self.record, **{key: value}))["action"], "reject")
        for key, val in (
            ("quality_pass", 1),
            ("throughput_tps", float("nan")),
            ("evidence_sha256", self.record["cells"][1]["evidence_sha256"]),
        ):
            data = deepcopy(self.record)
            data["cells"][0][key] = val
            self.assertEqual(self.route(data)["action"], "reject")
        self.case["baseline_goals"][0]["max_ttft_ms"] = 20
        self.assertEqual(self.route(self.record)["action"], "reject")


if __name__ == "__main__":
    unittest.main()
