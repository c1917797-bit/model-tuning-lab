"""Private visual and draft replay, including cross-component counterexamples."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import switch_aux_planning_cases as mixed
import switch_draft_trace_cases as draft
import switch_joint_cases as paired
import switch_speculation_cases as fixture
import switch_visual_trace_cases as visual

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_aux_trace as audit
    import switch_joint as joint
    import switch_joint_evidence as evidence
    import switch_joint_rank as rank
    import switch_profile
    import switch_space as space
    import switch_speculation as spec
    import switch_visual_trace as tower
    from switch_trial import digest
finally:
    sys.path.pop(0)


def example(*, vision=True, history=True, small=True):
    """Entirely synthetic traces. No checkpoint, execution or real review."""
    case = mixed.example()
    if small:
        case["workloads"] = case["workloads"][:1]
        key = digest(case["workloads"][0])
        packets = case["speculation"]["history"]
        case["speculation"]["history"] = [
            p for p in packets if p["payload"]["workload_sha256"] == key
        ]
    trace = dict(schema=audit.SCHEMA, runtime_sha256=case["speculation"]["runtime_sha256"])
    prompts = {}
    if vision:
        trace["visual"] = visual.trace_for(case)
        prompts = tower.verify(case, trace["visual"])["prompts"]
    else:
        case["model"].pop("vision_config")
        case["workloads"][0].pop("vision")
        for p in case["speculation"]["history"]:
            p["payload"]["workload_sha256"] = digest(case["workloads"][0])
    if history:
        raw = trace["draft"] = draft.trace_for(case, prompts=prompts)
        trace["references"] = [
            deepcopy(p["reference"]) for p in raw["packets"][: len(case["workloads"])]
        ]
    else:
        case.pop("speculation")
        trace["references"] = [
            [
                dict(id=i, prompt_sha256=s, answer_sha256=digest(["test", i]))
                for i, s in enumerate(prompts[digest(w)])
            ]
            for w in case["workloads"]
        ]
    trace["target_sha256"] = spec.target_sha256(case)
    case[audit.PIN] = digest(trace)
    return case, trace


class TraceCases(unittest.TestCase):
    def setUp(self):
        self.case, self.raw = example()
        self.profile = switch_profile.analyze(joint.EXAMPLES / "compute", expected_ranks=4)
        self.policy = joint.defaults(self.case, self.profile, aux_trace=self.raw)
        self.design = space.enumerate_space(self.case)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def plan(self, receipts=()):
        return rank.plan(
            self.case, self.design, self.profile, self.policy, receipts, aux_trace=self.raw
        )

    def receipt(self):
        fixture = paired.Decisions()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.case = self.case
        fixture.policy = self.policy
        fixture.ref = self.raw["references"]
        req = self.plan()["decision"]["request"]
        receipt = fixture.simulate(req)
        for cell, work in zip(receipt["cells"], self.case["workloads"]):
            for pair in cell["pairs"]:
                for arm in pair:
                    for request in arm["requests"]:
                        request["tokens"] = work["output_tokens"]
        return receipt

    def test_strict_pin_or_no_trace_and_never_admit_service(self):
        c, p = self.case, self.profile
        with self.assertRaisesRegex(ValueError, "missing private"):
            rank.plan(c, self.design, p, self.policy)
        with self.assertRaisesRegex(ValueError, "offline"):
            rank.plan(c, self.design, p, dict(self.policy, scope="service"), aux_trace=self.raw)
        with self.assertRaisesRegex(ValueError, "offline"):
            evidence.validate_policy(c, p, dict(self.policy, scope="service"))
        with self.assertRaisesRegex(ValueError, "space drift"):
            rank.plan(c, dict(self.design, candidates=[]), p, self.policy, aux_trace=self.raw)
        for key in ("draft", "visual"):
            raw = deepcopy(self.raw)
            raw.pop(key)
            with self.assertRaisesRegex(ValueError, "fields"):
                audit.verify(dict(c, auxiliary_trace_sha256=digest(raw)), raw)
        c.pop(audit.PIN)
        with self.assertRaisesRegex(ValueError, "trace drift"):
            audit.verify(c, self.raw)
        report, _ = audit.verify(c, self.raw, preflight=True)
        self.assertEqual(report[audit.PIN], digest(self.raw))

    def test_no_transfer_or_public_tokens_and_selected_step_has_bound_identity(self):
        for vision, history in ((True, False), (False, True), (True, True)):
            c, raw = example(vision=vision, history=history)
            policy = joint.defaults(c, self.profile, aux_trace=raw)
            plan = rank.plan(c, space.enumerate_space(c), self.profile, policy, aux_trace=raw)
            check = plan["auxiliary_audit"]
            self.assertEqual(("visual" in check, "draft" in check), (vision, history))
            self.assertFalse(check["service_evidence"])
            self.assertEqual(plan["decision"]["request"]["case_sha256"], digest(c))
            self.assertNotIn("sample_ids", json.dumps(plan))
            self.assertNotIn("input_ids", json.dumps(plan))
            self.assertTrue(all(not row["transfer"] for row in plan["decision"]["ranking"]))

    def test_visual_record_is_not_an_independent_draft_sample(self):
        case, raw = self.case, self.raw
        packet = raw["draft"]["packets"][0]
        run = packet["runs"][0]
        run["native"]["sample_sha256"] = digest(raw["visual"])
        history = case["speculation"]["history"][0]
        history["payload"]["runs"][0]["sample_sha256"] = digest(run)
        history["payload"]["evidence_sha256"] = digest(packet)
        fixture._seal(history)
        case[audit.PIN] = digest(raw)
        with self.assertRaisesRegex(ValueError, "across roles"):
            audit.verify(case, raw)

    def test_target_receipt_cannot_reuse_an_individual_historical_arm(self):
        receipt = self.receipt()
        plan = self.plan([receipt])
        self.assertEqual(len(plan["observations"]), 1)
        batch = receipt["cells"][0]["pairs"][0][0]
        for role in ("native", "treatment"):
            old = self.raw["draft"]["packets"][0]["runs"][0][role]["sample_sha256"]
            batch["sample_id"] = old
            with self.assertRaisesRegex(ValueError, "already included"):
                self.plan([receipt])

    def test_new_control_preserves_private_bindings_and_disjoint_samples(self):
        result = self.plan([self.receipt()])
        after = dict(self.profile, evidence_sha256=digest("fresh"))
        future = joint.preview(
            self.case, self.policy, result, after, self.folder, aux_trace=self.raw
        )
        self.assertEqual(result["auxiliary_audit"], future["auxiliary_audit"])
        self.assertNotEqual(
            result["requests"][0]["candidate"], future["decision"]["request"]["candidate"]
        )
        c, policy = (
            joint.load(self.folder / ("next-" + name + ".json")) for name in ("case", "policy")
        )
        with self.assertRaisesRegex(ValueError, "missing private"):
            rank.plan(c, space.enumerate_space(c), after, policy)

    def test_even_a_rehashed_mixed_trace_needs_matching_visual_inputs_and_outputs(self):
        c, trace = self.case, self.raw
        req = trace["visual"]["workloads"][0]["requests"][0]
        req["items"][0]["media_sha256"] = digest("different pixels")
        with self.assertRaisesRegex(ValueError, "drift"):
            audit.verify(c, trace)
        c[audit.PIN] = digest(trace)
        with self.assertRaisesRegex(ValueError, "visual prompts"):
            audit.verify(c, trace)
        c, trace = example()
        trace["references"][0][0]["answer_sha256"] = digest("different answer")
        c[audit.PIN] = digest(trace)
        with self.assertRaisesRegex(ValueError, "reference mismatch"):
            audit.verify(c, trace)

    def test_config_vocabulary_and_special_ids_are_not_just_filenames(self):
        case, raw = self.case, self.raw
        p = raw["visual"]["processor"]
        root, text = p["special_ids"]
        config = dict(root, text_config=dict(text, vocab_size=p["vocab_size"]))
        path = self.folder / "config.json"
        for change in (False, True):
            if change:
                config["image_token_id"] += 1
            path.write_bytes(json.dumps(config).encode())
            case["model"]["config_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            if change:
                with self.assertRaisesRegex(ValueError, "special IDs"):
                    audit.check_config(case, raw, self.folder)
            else:
                audit.check_config(case, raw, path)
        path.write_text('{"schema":"one","schema":"two"}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit.read(path)

    def test_private_cli_replays_without_copying_tokens_or_media(self):
        c, raw = example(small=False)
        out = self.folder / "out"
        src, trace = self.folder / "case.json", self.folder / "private.json"
        trace.write_bytes(json.dumps(raw).encode())
        src.write_bytes(json.dumps({k: v for k, v in c.items() if k != audit.PIN}).encode())
        base = [sys.executable, "-B", "-X", "utf8"]
        preflight = subprocess.check_output(
            [*base, "scripts/switch_aux_trace.py", src, trace], cwd=ROOT
        )
        self.assertEqual(json.loads(preflight)[audit.PIN], c[audit.PIN])
        src.write_bytes(json.dumps(c).encode())
        cmd = [
            *base,
            "scripts/switch_loop.py",
            "joint",
            "plan",
            src,
            "examples/switch_profile/compute",
        ]
        for mode in ("--out", "--replay"):
            result = subprocess.run(
                [*cmd, "--aux-trace", trace, mode, out], capture_output=True, cwd=ROOT
            )
            self.assertEqual(result.returncode, 0, result.stderr[-700:])
            summary = json.loads(result.stdout)
            proof = summary["auxiliary_audit"]
            self.assertEqual(proof["draft"]["runs"], 36)
            self.assertEqual(proof["draft"]["rounds"], 5544)
            self.assertEqual(proof["visual"]["visual_tokens"], 16)
            self.assertEqual(summary["next_request"]["treatment"]["mtp"], 2)
            self.assertFalse(summary["deployment_permitted"])
        self.assertTrue(summary["replayed"])
        for path in out.rglob("*.json"):
            for key in (
                b'"input_ids"',
                b'"media_sha256"',
                b'"pixels_sha256"',
                b'"draft_end_ns"',
                b'"first_token"',
            ):
                self.assertNotIn(key, path.read_bytes())
        missing = subprocess.run([*cmd, "--replay", out], capture_output=True, cwd=ROOT)
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn(b"private auxiliary trace", missing.stderr)
