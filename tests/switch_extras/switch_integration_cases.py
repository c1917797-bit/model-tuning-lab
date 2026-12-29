"""Private CPU fixtures. 'service' is a schema test only; no evidence is registered."""

from copy import deepcopy
from datetime import date, timedelta
import hashlib
import json
import subprocess
import sys
import unittest

import switch_transition_cases as cases
from switch_transition_cases import ROOT, assess, digest
from switch_adaptation import prepare, verify
from switch_state_trace import cache_digest, summarize
from switch_trial import script_id


class IntegrationTests(unittest.TestCase):
    route = cases.TransitionTests.route

    def setUp(self):
        cases.TransitionTests.setUp(self)
        self.root = self.source.parent
        self.case.pop("evidence")
        self.case["max_trials"] = 64
        self.record["case_sha256"] = digest(self.case)
        # Only the target fixture's framework metadata changes.
        old = dict(json.loads(self.source.read_text()), transformers_version="earlier")
        self.source.write_text(json.dumps(old))
        self.catalog["source_sha256"] = cases.inspect_config(self.source)["sha256"]
        self.catalog["options"] = dict(
            stable=dict(mode="reuse", covers=["ffn", "attention", "cache"], cost=0),
            configure=dict(mode="adapt", kind="configuration", covers=["graph"], cost=1),
            bind=dict(mode="adapt", kind="interface", covers=["model"], cost=2),
            unselected=dict(mode="new", covers=["graph", "model"], cost=9),
        )
        self.work = self.route()["integration_request"]
        self.bundle = self.root / "incoming"
        self.bundle.mkdir()
        self.source_code = self.bundle / "adapter.py"
        self.source_code.write_bytes(
            b"raise RuntimeError('never import')\nclass Block:\n def forward(self, token, *, cache): pass\n"
        )
        self.spec = dict(
            file="adapter.py",
            symbol="Block.forward",
            positional=2,
            keywords=["cache"],
            source_sha256=hashlib.sha256(self.source_code.read_bytes()).hexdigest(),
        )
        self.result = dict(
            schema="switch-integration/v1",
            scope="offline",
            author="author",
            request_sha256=digest(self.work),
            runtime_sha256=self.record["runtime_sha256"],
            active=["configure", "bind", "stable"],
            input_sha256=digest("short example"),
            checks=dict(
                configure=dict(
                    delivery="configuration",
                    covers=["graph"],
                    settings=deepcopy(self.case["baseline"]),
                ),
                bind=dict(delivery="upstream", covers=["model"], interfaces=dict(model=self.spec)),
            ),
        )
        self.review = dict(
            schema="switch-integration-review/v1",
            state="adopted",
            reviewer="owner",
            reviewed_on=str(date.today() - timedelta(days=1)),
            review_by=str(date.today() + timedelta(days=1)),
        )
        self.probes = {}
        for arm in ("native", "adapted"):
            self.probes[arm] = dict(
                arm=arm,
                scope="offline",
                request_sha256=digest(self.work),
                input_sha256=self.result["input_sha256"],
                runtime_sha256=self.record["runtime_sha256"],
                run_sha256=digest(arm),
                stages={
                    phase: dict(
                        layers=[digest([phase, i]) for i in range(4)], output_sha256=digest(phase)
                    )
                    for phase in ("prefill", "decode")
                },
            )
        self.write()

    def write(self, *, update_binding=True):
        if update_binding:
            self.probes["adapted"]["binding_sha256"] = digest(
                [self.result["active"], self.result["checks"]]
            )
        for arm, data in self.probes.items():
            (self.bundle / (arm + ".json")).write_text(json.dumps(data))
            self.result[arm + "_sha256"] = digest(data)
        self.review["result_sha256"] = digest(self.result)
        for key, row in (("result", self.result), ("review", self.review)):
            (self.bundle / (key + ".json")).write_text(json.dumps(row))

    def resume(self, baseline=None):
        row = assess(
            self.case, self.source, self.target, self.catalog, baseline, integration=self.bundle
        )
        for k in ("device_requested", "operator_change_authorized", "deployment_permitted"):
            self.assertFalse(row[k])
        return row

    def test_return_preserves_plan_and_never_promotes_cpu_results(self):
        original = self.route()
        self.assertEqual(original["action"], "review_integration")
        resumed = self.resume()
        self.assertEqual(resumed["action"], "profile_and_tune", resumed["reason"])
        self.assertTrue(resumed["diagnostic_only"])
        self.assertEqual(resumed["integration_gaps"], [])
        self.assertEqual(resumed["integration"]["resolved"], ["bind", "configure"])
        for k in ("changed", "cost_hours", "selected", "request_sha256"):
            self.assertEqual(original[k], resumed[k])
        self.record["admission_sha256"] = resumed["admission_sha256"]
        self.assertEqual(self.resume(self.record)["action"], "reject")

    def test_prepare_uses_actual_artifacts_and_cannot_self_review_or_overwrite(self):
        destination = self.root / "staging"
        destination.mkdir()
        for path in (self.source_code, self.bundle / "native.json", self.bundle / "adapted.json"):
            (destination / path.name).write_bytes(path.read_bytes())
        self.bundle = destination
        bindings = {k: self.result[k] for k in ("active", "checks")}
        (destination / "bindings.json").write_text(json.dumps(bindings))
        with self.assertRaisesRegex(ValueError, "different case"):
            prepare(destination, self.work, dict(self.case, price={}), "author")
        self.assertFalse((destination / "result.json").exists())
        result = prepare(destination, self.work, self.case, "author")
        self.assertEqual(result["action"], "independent_review_required")
        self.assertEqual(result["result_sha256"], self.review["result_sha256"])
        self.assertFalse((destination / "review.json").exists())
        self.assertEqual(self.resume()["action"], "reject")
        with self.assertRaises(FileExistsError):
            prepare(destination, self.work, self.case, "author")
        (destination / "review.json").write_text(json.dumps(self.review))
        self.assertEqual(self.resume()["action"], "profile_and_tune")
        (destination / "bindings.json").write_text('{"active":[],"checks":{}}')
        self.assertEqual(self.resume()["action"], "reject")

    def test_blind_layer_hashes_cannot_approve_service_without_cache_trace(self):
        self.result["scope"] = "service"
        for probe in self.probes.values():
            probe["scope"] = "service"
        self.write()
        self.assertEqual(self.resume()["action"], "reject")

    def service_inputs(self):
        """Private JSON only. Model an independent collector without invoking any runtime."""
        layout = ["full_attention", "linear_attention"] * 2
        config = dict(
            json.loads(self.target.read_text()),
            model_type="qwen3_5_text",
            layer_types=layout,
            linear_num_key_heads=4,
            linear_num_value_heads=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_conv_kernel_dim=4,
            vocab_size=32,
        )
        self.source.write_text(json.dumps(dict(config, transformers_version="earlier")))
        self.target.write_text(json.dumps(config))
        dst = cases.inspect_config(self.target)
        self.catalog["source_sha256"] = cases.inspect_config(self.source)["sha256"]
        self.catalog["target_sha256"] = dst["sha256"]
        self.catalog["options"]["stable"]["covers"].append("linear_attention")
        self.case["model"].update(
            config_sha256=dst["sha256"], architecture=dst["model_type"], structure=dst["features"]
        )
        self.case["state_probe"] = dict(
            input_sha256=digest([1, 2, 3]),
            weights_sha256=digest("fixture weights"),
            prompt_tokens=3,
            decode_steps=2,
            repeats=2,
            vocab_size=32,
        )
        self.record["case_sha256"] = digest(self.case)
        self.work = self.route()["integration_request"]
        spec = self.work["state_probe"]
        self.assertEqual(spec["layer_types"], layout)
        self.bundle = self.root / "private-service-fixture"
        self.bundle.mkdir()
        (self.bundle / self.source_code.name).write_bytes(self.source_code.read_bytes())
        bindings = {k: self.result[k] for k in ("active", "checks")}
        (self.bundle / "bindings.json").write_text(json.dumps(bindings))
        self.binding = digest([bindings["active"], bindings["checks"]])

        def tensor(*shape, role):
            return dict(dtype="BF16", shape=list(shape), sha256=digest(["test", role, shape]))

        steps = []
        for i in range(spec["decode_steps"] + 1):
            seq = spec["prompt_tokens"] + i
            layers = []
            for idx, kind in enumerate(layout):
                layer = dict(hidden=tensor(1, seq if i == 0 else 1, 128, role=[i, idx, "hidden"]))
                if kind == "full_attention":
                    layer["key"] = tensor(1, 4, seq, 32, role=[i, idx, "key"])
                    layer["value"] = tensor(1, 4, seq, 32, role=[i, idx, "value"])
                else:
                    layer["conv"] = tensor(1, 384, 4, role=[i, idx, "conv"])
                    layer["recurrent"] = tensor(1, 4, 32, 32, role=[i, idx, "recurrent"])
                layers.append(layer)
            steps.append(
                dict(
                    input_sha256=steps[-1]["token_sha256"] if i else spec["input_sha256"],
                    token_sha256=digest([i + 4]),
                    logits=tensor(1, 32, role=[i, "logits"]),
                    cache_before_sha256=cache_digest(steps[-1]["layers"]) if i else None,
                    layers=layers,
                )
            )
        self.traces = {}
        for arm in ("native", "adapted"):
            self.traces[arm] = dict(
                schema="switch-state-trace/v1",
                scope="service",
                arm=arm,
                request_sha256=digest(self.work),
                runtime_sha256=self.record["runtime_sha256"],
                producer_sha256=digest("external test collector"),
                weights_sha256=spec["weights_sha256"],
                input_sha256=spec["input_sha256"],
                runs=[
                    dict(run_id=digest([arm, j]), steps=deepcopy(steps))
                    for j in range(spec["repeats"])
                ],
            )
        self.traces["adapted"]["binding_sha256"] = self.binding

    def write_service_traces(self):
        for arm, trace in self.traces.items():
            # Summaries are produced separately. The verifier must also compare across arms.
            summary = summarize(trace, self.work, self.case, arm, self.binding, set())
            (self.bundle / (arm + ".trace.json")).write_text(json.dumps(trace))
            (self.bundle / (arm + ".json")).write_text(json.dumps(summary))

    def service_review(self):
        self.service_inputs()
        self.write_service_traces()
        summary = prepare(self.bundle, self.work, self.case, "author")
        self.assertEqual(summary["action"], "independent_review_required")
        self.assertEqual(self.resume()["action"], "reject")
        self.review["result_sha256"] = summary["result_sha256"]
        (self.bundle / "review.json").write_text(json.dumps(self.review))
        checked = verify(self.bundle, self.work, self.case)
        self.assertEqual(checked["states_sha256"], summary["states_sha256"])
        self.assertEqual(checked["scope"], "service")

    def test_service_schema_needs_a_fresh_runtime_bound_baseline_and_quality(self):
        self.service_review()
        row = self.resume()
        self.assertEqual(row["action"], "profile_and_tune")
        self.assertTrue(row["diagnostic_only"])
        self.assertEqual(self.resume(self.record)["action"], "reject")
        self.record["admission_sha256"] = row["admission_sha256"]
        self.assertEqual(self.resume(self.record)["action"], "keep_baseline")
        for changed in (
            dict(runtime_sha256=digest("other")),
            dict(schema="switch-baseline/v1"),
            dict(review_sha256=row["integration"]["review_sha256"]),
        ):
            self.assertEqual(self.resume(dict(self.record, **changed))["action"], "reject")
        self.record["cells"][-1]["ttft_ms"] = 11
        self.assertFalse(self.resume(self.record)["diagnostic_only"])
        self.record["cells"][0]["quality_pass"] = False
        self.assertEqual(self.resume(self.record)["action"], "review_quality")

    def test_service_rejects_changed_trace_under_a_valid_review(self):
        self.service_review()
        self.record["admission_sha256"] = self.resume()["admission_sha256"]
        self.assertEqual(self.resume(self.record)["action"], "keep_baseline")
        trace = self.traces["adapted"]
        step = trace["runs"][1]["steps"][1]
        for obj, key, value in (
            (trace, "weights_sha256", digest("other weights")),
            (step, "cache_before_sha256", digest("other state")),
            (step, "input_sha256", digest("other token")),
            (step["layers"][0]["key"], "shape", [1, 4, 3, 32]),
            (step["layers"][1]["conv"], "dtype", "FP32"),
            (step["layers"][0]["hidden"], "sha256", digest("altered activation")),
            (trace, "producer_sha256", digest("another producer")),
        ):
            with self.subTest(field=key, value=value):
                original = obj[key]
                obj[key] = value
                (self.bundle / "adapted.trace.json").write_text(json.dumps(trace))
                self.assertEqual(self.resume(self.record)["action"], "reject")
                obj[key] = original
        self.write_service_traces()
        self.assertEqual(self.resume(self.record)["action"], "keep_baseline")

    def test_service_rejects_cross_arm_run_reuse_even_with_fresh_summaries(self):
        self.service_inputs()
        self.traces["adapted"]["runs"][1]["run_id"] = self.traces["native"]["runs"][0]["run_id"]
        self.write_service_traces()
        with self.assertRaisesRegex(ValueError, "reused probe invocation"):
            prepare(self.bundle, self.work, self.case, "author")
        self.assertFalse((self.bundle / "result.json").exists())

    def test_service_rejects_local_cpu_collector_and_mixed_producers(self):
        self.service_inputs()
        self.traces["adapted"]["producer_sha256"] = digest("unrelated test collector")
        self.write_service_traces()
        with self.assertRaisesRegex(ValueError, "different probe producers"):
            prepare(self.bundle, self.work, self.case, "author")
        for arm, trace in self.traces.items():
            trace["producer_sha256"] = script_id("switch_state_capture.py")
            (self.bundle / (arm + ".trace.json")).write_text(json.dumps(trace))
        with self.assertRaisesRegex(ValueError, "offline producer"):
            prepare(self.bundle, self.work, self.case, "author")
        self.assertFalse((self.bundle / "result.json").exists())

    def test_service_requires_every_cache_role_in_frozen_layer_order(self):
        self.service_inputs()
        self.write_service_traces()
        for removed in ("key", "value", "conv", "recurrent", "hidden", None):
            with self.subTest(removed=removed):
                trace = deepcopy(self.traces["native"])
                for run in trace["runs"]:
                    layers = run["steps"][-1]["layers"]
                    if removed is None:
                        layers[0], layers[1] = layers[1], layers[0]
                    else:
                        layers[int(removed in ("conv", "recurrent"))].pop(removed)
                (self.bundle / "native.trace.json").write_text(json.dumps(trace))
                with self.assertRaisesRegex(ValueError, "step 2 layer"):
                    prepare(self.bundle, self.work, self.case, "author")
                self.assertFalse((self.bundle / "result.json").exists())

    def test_service_rejects_deterministic_cache_drift_even_when_tokens_match(self):
        self.service_inputs()
        for idx, role in ((0, "key"), (0, "value"), (1, "conv"), (1, "recurrent")):
            with self.subTest(role=role):
                runs = self.traces["adapted"]["runs"]
                for run in runs:
                    value = run["steps"][-1]["layers"][idx][role]
                    original = value["sha256"]
                    value["sha256"] = digest("wrong cache contents")
                self.write_service_traces()
                with self.assertRaisesRegex(ValueError, "first adapted state mismatch.*" + role):
                    prepare(self.bundle, self.work, self.case, "author")
                self.assertFalse((self.bundle / "result.json").exists())
                for run in runs:
                    run["steps"][-1]["layers"][idx][role]["sha256"] = original

    def test_stale_selection_and_mislabeled_completion(self):
        for obj, key, value in (
            (self.catalog, "evidence", "different catalog"),
            (self.case["model"], "weight_index_sha256", digest("other checkpoint")),
            (self.case["hardware"], "devices", 8),
            (self.case["baseline_goals"][0], "max_ttft_ms", 11),
            (self.catalog["options"]["bind"], "mode", "new"),
            (self.catalog["options"]["bind"], "kind", "operator"),
            (self.review, "reviewer", "author"),
            (self.review, "state", "pending"),
            (self.review, "review_by", str(date.today() - timedelta(days=1))),
            (self.result, "active", ["stable", "bind", "bind", "configure"]),
            (self.result, "active", ["stable", "unselected"]),
            (self.result, "checks", {"bind": self.result["checks"]["bind"]}),
            (self.result["checks"]["bind"], "delivery", "monkeypatch"),
            (self.result["checks"]["bind"], "covers", ["graph"]),
            (self.result["checks"]["configure"]["settings"], "tp", 1),
            (self.spec, "file", "../adapter.py"),
            (self.spec, "positional", 1),
            (self.spec, "keywords", ["state"]),
            (self.spec, "symbol", "Block.other"),
        ):
            with self.subTest(field=key, value=value):
                original = obj[key]
                obj[key] = value
                self.write()
                self.assertEqual(self.resume()["action"], "reject")
                obj[key] = original
        self.write()
        self.assertEqual(self.resume()["action"], "profile_and_tune")
        self.spec["symbol"] = "Block.forward"
        self.review["result_sha256"] = digest("unreviewed edit")
        (self.bundle / "review.json").write_text(json.dumps(self.review))
        self.assertEqual(self.resume()["action"], "reject")

    def test_short_probe_missing_states_reused_run_and_source_substitution(self):
        probe = self.probes["adapted"]
        for obj, key, value in (
            (probe, "input_sha256", digest("different tokens")),
            (probe, "run_sha256", self.probes["native"]["run_sha256"]),
            (probe, "binding_sha256", digest("other implementation")),
            (probe, "runtime_sha256", digest("other runtime")),
            (self.probes["native"], "runtime_sha256", digest("other native runtime")),
            (probe, "scope", "service"),
            (probe, "stages", {"prefill": probe["stages"]["prefill"]}),
            (probe["stages"]["decode"], "layers", [digest(i) for i in range(3)]),
            (probe["stages"]["prefill"], "output_sha256", digest("mismatch")),
            (probe["stages"]["decode"]["layers"], 3, digest("wrong state")),
        ):
            with self.subTest(field=key):
                original = obj[key]
                obj[key] = value
                self.write(update_binding=False)
                self.assertEqual(self.resume()["action"], "reject")
                obj[key] = original
        self.write()
        self.source_code.write_bytes(self.source_code.read_bytes() + b"Block = None\n")
        self.assertEqual(self.resume()["action"], "reject")
        self.spec["source_sha256"] = hashlib.sha256(self.source_code.read_bytes()).hexdigest()
        self.write()
        self.assertEqual(self.resume()["action"], "reject")
        self.source_code.write_bytes(
            self.source_code.read_bytes().replace(b"Block = None", b"Block.forward = None")
        )
        self.spec["source_sha256"] = hashlib.sha256(self.source_code.read_bytes()).hexdigest()
        self.write()
        self.assertEqual(self.resume()["action"], "reject")

    def test_repeated_layer_digest_is_not_a_complete_trace(self):
        for arm in self.probes.values():
            arm["stages"]["decode"]["layers"] = [digest("duplicate")] * 4
        self.write()
        self.assertIn("repeated probe", self.resume()["reason"])

    def test_cli_resume_replay_and_refuse_changed_model(self):
        for name, obj in (("case", self.case), ("catalog", self.catalog)):
            (self.root / (name + ".json")).write_text(json.dumps(obj))
        cmd = [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            "scripts/switch_loop.py",
            "joint",
            "plan",
            self.root / "case.json",
            ROOT / "examples/switch_profile/communication",
            "--source-config",
            self.source,
            "--target-config",
            self.target,
            "--implementations",
            self.root / "catalog.json",
        ]

        def run(*extra):
            return subprocess.run(
                [*cmd, *extra], cwd=ROOT, capture_output=True, encoding="utf-8", timeout=60
            )

        pending = self.root / "pending"
        initial = run("--out", pending)
        self.assertEqual(initial.returncode, 0, initial.stderr)
        self.assertEqual(json.loads((pending / "integration-request.json").read_text()), self.work)
        out = self.root / "resolved"
        for flag in ("--out", "--replay"):
            result = run("--integration", self.bundle, flag, out)
            self.assertEqual(result.returncode, 0, result.stderr)
            row = json.loads(result.stdout)
            self.assertEqual(row["action"], "screen")
            self.assertEqual(row["operator"], "configuration_or_diagnosis")
            self.assertFalse(row["deployment_permitted"])
        self.assertFalse((out / "delivery").exists())
        orphan = subprocess.run(
            [*cmd[:9], "--policy", out / "policy.json", "--out", self.root / "orphan"],
            cwd=ROOT,
            capture_output=True,
            encoding="utf-8",
            timeout=60,
        )
        self.assertIn("bound policy requires the reviewed transition", orphan.stderr)
        policy = json.loads((out / "policy.json").read_text())
        self.assertEqual(policy["runtime_sha256"], self.record["runtime_sha256"])
        self.assertEqual(
            policy["transition_sha256"], digest([self.resume()["admission_sha256"], None])
        )
        self.case["model"]["weight_index_sha256"] = digest("unreviewed")
        (self.root / "case.json").write_text(json.dumps(self.case))
        self.assertIn("drift", run("--replay", pending).stderr)
        self.assertIn("drift", run("--integration", self.bundle, "--replay", out).stderr)
