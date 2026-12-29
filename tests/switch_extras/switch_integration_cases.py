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
from switch_adaptation import prepare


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

    def test_service_schema_needs_a_fresh_runtime_bound_baseline_and_quality(self):
        self.result["scope"] = "service"
        for probe in self.probes.values():
            probe["scope"] = "service"
        self.write()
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
