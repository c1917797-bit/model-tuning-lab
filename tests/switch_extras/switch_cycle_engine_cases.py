"""Exercise the actual four-rank profile / screen / reprofile path with explicit fixtures."""

from contextlib import contextmanager
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import switch_cycle_profile_cases as profiles
import switch_large_dispatch_cases as fx
import switch_large_cycle_cases as fixed

with patch.object(sys, "path", [str(fx.fx.ROOT / "scripts"), *sys.path]):
    import switch_cycle
    import switch_cycle_engine as cycle

digest = cycle.digest


class FinalDispatch(unittest.TestCase):
    def setUp(self):
        self.lab = fixed.Sections()
        self.lab.setUp()
        self.addCleanup(self.lab.doCleanups)
        self.root, self.job = self.lab.root, self.lab.kw["job"]
        self.grants = []
        self.audit, self.settle = self.lab.kw["audit"], self.lab.settle
        self.open_session = self.fail

    def authorize(self, req):
        self.grants.append(req.get("action", "fixed"))
        return digest(req)

    def register(self, payload):
        return self.lab.kw["initial"]

    def test_concurrent_hold_precedes_quality_and_feedback_even_on_replay(self):
        import switch_rank_runtime

        self.lab.require_concurrent()
        self.public_quality = self.fail
        with (
            patch.object(switch_rank_runtime, "make_factory", return_value=self.lab.fx.factory),
            patch.object(cycle, "_history", side_effect=self.fail),
        ):
            for options in (
                dict(max_sections=4),
                dict(max_sections=0, quality_request={"passed": True}, quality_activate=self.fail),
            ):
                out = cycle._finish(self.root, self.root, self.job, self.job, self, {}, options)
                self.assertEqual(out["action"], "need_concurrent")
                self.assertEqual(out["completed_sections"], 4)
                self.assertNotIn("feedback", out)
                self.assertEqual({k: out[k] for k in self.lab.service}, self.lab.service)
            self.assertEqual(self.grants, ["open_register", *(["fixed"] * 4)])
            self.assertFalse(list(self.root.glob("assessment-*.json")))

    def test_patch_binding_does_not_allow_a_runtime_alias(self):
        plan = self.lab.fx.plan
        arms = plan["arms"]
        runtime = digest("reviewed runtime")
        arms["new_optimized"]["runtime_sha256"] = runtime
        item = dict(
            schema="switch-cycle-patch/v1",
            review_sha256=self.job["review_sha256"],
            config_sha256=digest(plan["preflight"]["profiles"]["configs"]["new_optimized"]),
            native_runtime_sha256=arms["new_native"]["runtime_sha256"],
            runtime_sha256=runtime,
            patch_sha256=digest("code"),
        )
        self.assertEqual(cycle._binding((item, digest(item)), self.job, plan), digest("code"))
        arms["new_optimized"]["runtime_sha256"] = item["native_runtime_sha256"]
        with self.assertRaises(ValueError):
            cycle._binding((item, digest(item)), self.job, plan)

    def test_fixed_dispatch_writes_veto_for_feedback_and_replay_never_relaunches(self):
        import switch_rank_runtime

        self.lab.veto = True
        decision = dict(action="performance_veto", feedback={"veto": True}, withheld_configs=["x"])

        def finish(**kw):
            return cycle._finish(
                self.root,
                self.root,
                self.job,
                self.job,
                self,
                dict(deployment_permitted=False),
                dict(max_sections=4, **kw),
            )

        with (
            patch.object(switch_rank_runtime, "make_factory", return_value=self.lab.fx.factory),
            patch.object(cycle, "_history", return_value=decision) as feedback,
        ):
            result = finish()
            doc = cycle.joint.load(feedback.call_args.args[-1])
            self.assertEqual(len(doc["receipts"]), 2)
            self.assertEqual(result["action"], "performance_veto")
            self.assertEqual(result["withheld_configs"], ["x"])
            self.assertTrue(result["feedback"]["veto"])
            self.assertEqual(result, finish(expected_sha256=result["fixed_sha256"]))
        self.assertEqual(self.grants, ["open_register", "fixed", "fixed"])
        self.assertEqual(len(self.lab.settlements), 2)

    def test_quality_requires_independent_grant_and_replays_without_regeneration(self):
        import switch_cycle_quality as quality
        import switch_rank_runtime

        calls = []
        contract = dict(fixture=True)
        request = dict(spec={"fixture": True})

        def collect(plan, obs, given, *, activate=None):
            if activate is None:
                return dict(quality=dict(status="missing", reason="missing_engine"))
            self.assertEqual(self.grants[-1], "quality")
            self.assertEqual(given["contract_sha256"], digest(contract))
            calls.append(given)
            return dict(evidence=dict(paths={}, contract_sha256=digest(contract)))

        def finish(**kw):
            opts = dict(max_sections=4, quality_request=request, quality_activate=self.fail)
            return cycle._finish(
                self.root, self.root, self.job, self.job, self, {}, dict(opts, **kw)
            )

        veto = dict(status="regression", passed=False, veto=True)
        decision = dict(action="quality_veto", feedback={"veto": True}, withheld_configs=["x"])
        with (
            patch.object(switch_rank_runtime, "make_factory", return_value=self.lab.fx.factory),
            patch.object(cycle, "_history", return_value=decision) as feedback,
            patch.object(quality, "freeze", return_value=contract),
            patch.object(quality, "collect", side_effect=collect),
            patch.object(quality.large, "assess", return_value=veto),
        ):
            result = finish()
            self.assertEqual(result["action"], "quality_veto")
            self.assertTrue(result["feedback"]["veto"])
            doc = cycle.joint.load(feedback.call_args.args[-1])
            self.assertEqual(len(doc["receipts"]), 4)
            self.assertEqual(doc["quality"]["contract_sha256"], digest(contract))
            replay = finish(expected_sha256=result["fixed_sha256"], max_sections=0)
            self.assertEqual(replay["action"], "quality_veto")
            with self.assertRaisesRegex(ValueError, "different quality request"):
                finish(quality_request=dict(request, contract_sha256=digest("stale")))
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.grants, ["open_register", *(["fixed"] * 4), "quality"])
        self.assertEqual(len(self.lab.settlements), 4)


class EngineCycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = fx.LargeDispatch
        cls.addClassCleanup(source.doClassCleanups)
        source.setUpClass()
        cls.inputs = dict(zip(("source", "target", "case", "catalog"), source.args), **source.kw)
        cls.lab = source.lab

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.logs = []
        self.activations = {}
        self.releases = []
        self.grants = []
        self.sessions = []
        with_runtime = patch.object(profiles, "IDENTITY", self.lab.policy["runtime_sha256"])
        with_runtime.start()
        self.addCleanup(with_runtime.stop)

    def open_profile(self, name, settings):
        sess = profiles.Session(name, settings, None)
        # Give each capture its own time window while preserving the issued run ID.
        original = sess.step
        offset = len(self.sessions) * 10_000_000

        def step(run, phase, index):
            original(run, phase, index)
            for worker in sess.members:
                for field in ("start_ns", "end_ns"):
                    worker.window[field] += offset

        sess.step = step
        self.sessions.append(sess)
        return sess

    def audit(self, record):
        self.logs.append(record)

    def authorize(self, request):
        self.grants.append(request["action"])
        return digest(request)

    @contextmanager
    def activate(self, arm, cfg, sid):
        self.activations[sid] = arm
        proof = dict(
            activation=cfg,
            sample_id=sid,
            runtime_sha256=self.lab.policy["runtime_sha256"],
            rank_proofs={str(i): digest([sid, i]) for i in range(4)},
        )
        try:
            yield proof
        finally:
            proof["released"] = True
            self.releases.append(sid)

    def stream(self, i, key, sid, deadline, stop):
        yield dict(token_id=1)
        time.sleep(0.001)
        yield dict(token_id=2)
        yield dict(
            id=key,
            sample_id=sid,
            finish="stop",
            input_tokens=self.lab.case["workloads"][i]["input_tokens"],
            prompt_sha256=self.lab.ref[i][key]["prompt_sha256"],
        )

    def invoke(self, **kw):
        inputs = self.inputs.copy()
        src, dst = inputs.pop("source"), inputs.pop("target")
        engine = dict(
            inputs=inputs,
            runtime=self,
            references=self.lab.ref,
            policy={"output_mode": "natural"},
            study="trial",
            **kw,
        )
        return switch_cycle.run(src, dst, self.root, engine=engine)

    def test_cannot_redirect_model_paths_or_override_host_policy_from_cpu(self):
        src, dst = self.inputs["source"], self.inputs["target"]
        for extra in ({}, {"plan_only": True}, {"threads": 2}):
            with self.assertRaises(ValueError):
                switch_cycle.run(src, dst, self.root, engine=dict(inputs=self.inputs), **extra)
        self.assertFalse(self.sessions)

    def test_denial_and_wrong_references_never_open_engine(self):
        with patch.object(self, "authorize", return_value=True):
            with self.assertRaisesRegex(ValueError, "authorization"):
                self.invoke()
        self.assertFalse(self.sessions)
        with patch.object(self.lab, "ref", []):
            with self.assertRaisesRegex(ValueError, "references"):
                self.invoke()
        self.assertFalse(self.sessions)

    def test_profile_only_does_not_bypass_formal_checks(self):
        result = self.invoke()
        self.assertEqual(result["action"], "diagnostic_only")
        self.assertEqual(self.grants, ["baseline"])
        self.assertTrue(self.sessions[0].closed)
        self.assertFalse(self.activations)

    def test_paired_profiles_feedback_and_idempotent_resume(self):
        real = cycle.joint.evidence._batch

        def controlled(stream, sid, *args):
            data = real(stream, sid, *args)
            scale = 2 if self.activations[sid] == "control" else 1
            for row in data:
                row.update(first_ms=scale, last_ms=scale * 2, end_ms=scale * 3)
            return data

        with patch.object(cycle.joint.evidence, "_batch", controlled):
            result = self.invoke(diagnostic_only=True)
        self.assertTrue(result["synthetic_trace"])
        self.assertEqual(result["action"], "diagnostic_only")
        self.assertEqual(result["screen_result"], "screening_pass")
        self.assertEqual(self.grants, ["baseline", "screen_and_reprofile"])
        self.assertEqual(len(result["steps"]), 1)
        self.assertTrue(result["steps"][0]["profile_change"])
        self.assertEqual(len(self.sessions), 2)
        self.assertEqual(len(self.activations), 16)
        self.assertEqual(set(self.releases), set(self.activations))
        self.assertTrue(all(s.closed for s in self.sessions))
        replay = self.invoke(
            expected_sha256=result["screen_sha256"], diagnostic_only=True, max_trials=0
        )
        self.assertEqual(result, replay)
        self.assertEqual(len(self.sessions), 2)
        with self.assertRaises(ValueError):
            self.invoke(expected_sha256=result["screen_sha256"])
        (self.root / "studies" / "trial" / "trial-0000" / "paired.json").write_text("{}")
        with self.assertRaises(ValueError):
            self.invoke(diagnostic_only=True)
        self.assertEqual(len(self.sessions), 2)

    def test_open_interruption_is_not_implicitly_retried(self):
        with patch.object(self, "open_profile", side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                self.invoke()
        self.assertEqual(self.invoke()["action"], "interrupted")
        self.assertFalse(self.sessions)
