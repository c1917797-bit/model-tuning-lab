"""Host contract tests. No framework import, accelerator, model generation or scheduler."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_ascend_host as host
    import switch_ascend_public_quality as public
    from switch_trial import digest


class Host(unittest.TestCase):
    def setUp(self):
        private = tempfile.TemporaryDirectory()
        self.addCleanup(private.cleanup)
        self.root = Path(private.name)
        h = self.host = host.Runtime.__new__(host.Runtime)
        h.coordinated_dp = False
        h.replica_arm = None
        h.target_replicas = False
        h.trial = None
        h.image = {"versions": {"vllm_ascend": "0.30.0"}}
        h.patch_pin = None
        h.package_sha256 = digest("observer archive")
        h.native = host.identity(h.image, h.package_sha256)
        h.count = 2
        h.billing = NS(grant={"hardware_sha256": digest("hardware")}, root=self.root)
        h.stops, h.arms = {}, {}
        h.roots = {side: self.root / side for side in ("source", "target")}
        h.case = {"checkpoints": {}}
        for side, path in h.roots.items():
            path.mkdir()
            (path / "generation_config.json").write_text('{"eos_token_id":[91, 93]}')
            h.case["checkpoints"][side] = dict(
                weights_sha256=digest(side), tokenizer_bundle_sha256=digest("tok " + side)
            )
        cfg = dict(
            tp=2,
            pp=1,
            dp=1,
            max_num_seqs=16,
            max_num_batched_tokens=1024,
            max_model_len=3072,
            kv_cache_gib=10,
            prefix_cache=0,
            graph=0,
            mtp=0,
            prefill_chunk=256,
            batch=16,
        )
        self.treatment = dict(cfg, max_num_batched_tokens=2048)
        profiles = dict(
            new={}, old={}, configs=dict(new_native=cfg, old_best=cfg, new_optimized=self.treatment)
        )
        self.plan = dict(
            scope="offline_engine",
            preflight=dict(engine_inputs_checked=True, profiles=profiles),
            arms={},
        )
        for name, role in host.prep.ROLES.items():
            ref = h.case["checkpoints"][host.prep.SIDES[role]]
            pin = (
                h.native
                if name != "new_optimized"
                else host.candidate_identity(h.image, h.package_sha256, self.treatment, True)
            )
            self.plan["arms"][name] = dict(
                model_sha256=ref["weights_sha256"],
                tokenizer_sha256=ref["tokenizer_bundle_sha256"],
                devices=2,
                hardware_sha256=h.billing.grant["hardware_sha256"],
                runtime_sha256=pin,
                stop_contract=dict(stop_ids=[91, 93]),
            )

    def test_configuration_only_candidate_has_distinct_bound_runtime(self):
        h = self.host
        h.bind_plan(self.plan, None)
        self.assertNotEqual(h.arms["new_optimized"]["runtime_sha256"], h.native)
        self.assertEqual(h.stops["new_native"], [91, 93])
        self.assertEqual(h.plan, self.plan)
        self.treatment["max_num_seqs"] = 19
        with self.assertRaisesRegex(ValueError, "identity"):
            h.bind_plan(self.plan, None)

    def test_wrong_role_stop_or_chunk_cannot_start(self):
        h = self.host
        for key, value in (("runtime_sha256", h.native), ("stop_contract", {"stop_ids": [93]})):
            bad = deepcopy(self.plan)
            bad["arms"]["new_optimized"][key] = value
            with self.assertRaises(ValueError):
                h.bind_plan(bad, None)
        self.treatment["chunked_prefill"] = False
        with self.assertRaisesRegex(ValueError, "identity"):
            h.bind_plan(self.plan, None)
        with self.assertRaisesRegex(ValueError, "chunking"):
            host.candidate_identity(h.image, h.package_sha256, self.treatment, True)

    def test_wrong_mapping_or_patch_cannot_start(self):
        grant = dict(resources=[7, 4])
        self.assertEqual(host._mapping("4,5,7", "2,0", grant), 2)
        for out, inner in (("4,5,7", "0,2"), ("7,4", "0,0"), ("07,4", "0,1"), (None, "1,0")):
            with self.assertRaises(ValueError):
                host._mapping(out, inner, grant)
        with self.assertRaisesRegex(ValueError, "unreviewed"):
            self.host.bind_plan(self.plan, digest("unexpected patch"))

    def test_profile_cannot_change_ids_at_constant_length(self):
        h = self.host
        h.profiles = [[2, 4]]
        h.profile_inputs_sha256 = digest([[2, 3]])
        with self.assertRaisesRegex(ValueError, "prompt drift"):
            h.open_profile("unused", {})

    def test_profile_capacity_before_lease_or_launch(self):
        cfg = dict(self.treatment, max_num_seqs=1, prefill_chunk=2, max_model_len=132)
        host._profile_capacity([[1, 2]], cfg, True)
        host._profile_capacity([[1, 2, 3]], cfg, False)
        for prompts, chunk in (([[1, 2], [3, 4]], True), ([[1, 2, 3]], True), ([[1] * 4], False)):
            with self.assertRaisesRegex(ValueError, "cannot fit"):
                host._profile_capacity(prompts, cfg, chunk)

    def test_exit_must_cover_the_child_group(self):
        with patch.object(host.launch.os, "killpg", create=True) as alive:
            self.assertFalse(host.launch._group_exited(712))
            alive.assert_called_with(712, 0)
            alive.side_effect = PermissionError
            self.assertFalse(host.launch._group_exited(712))
            alive.side_effect = ProcessLookupError
            self.assertTrue(host.launch._group_exited(712))

    def test_partial_or_uniformly_wrong_rank_settings_cannot_pass_activation(self):
        reviewed = host.probe.expected_settings(self.treatment)
        ranks = [
            dict(world=2, device=i, settings=reviewed, activation_sha256=digest(i))
            for i in range(2)
        ]
        self.assertEqual(host._ranks(ranks, self.treatment, 2), [digest(0), digest(1)])
        for settings in (dict(tp=2), dict(reviewed, prefill_chunk=128)):
            with (
                self.subTest(settings=settings),
                self.assertRaisesRegex(ValueError, "scheduler drift"),
            ):
                host._ranks([dict(r, settings=settings) for r in ranks], self.treatment, 2)

    def test_rank_drift_on_screen_exit_prevents_release_proof(self):
        from contextlib import nullcontext

        h = self.host
        h.references, h.prompts, h.pins, h.timeout, h.screen = [], [], {}, 1, None
        h.billing.active = dict(purpose="screen")
        h.screen_inputs, h.screen_inputs_sha256 = {}, digest({})
        ended = []
        h.start = lambda *a: NS(verify=lambda: {}, close=lambda: ended.append(True) or True)
        h.audit = digest
        ranks = [
            dict(
                device=i,
                world=2,
                settings=host.probe.expected_settings(self.treatment),
                patch_sha256=None,
                activation_sha256=digest(i),
                state_sha256=digest([i]),
            )
            for i in range(2)
        ]
        after = deepcopy(ranks)
        after[1]["state_sha256"] = digest("other pid")
        with (
            patch.object(host.probe, "inspect_workers", side_effect=[ranks, after]),
            patch.object(host.screening, "Screen", return_value=nullcontext("stream")),
        ):
            with self.assertRaisesRegex(ValueError, "rank state changed"):
                with h._activate("new_native", self.treatment, digest("request")) as proof:
                    self.assertEqual(h.screen, "stream")
            self.assertNotIn("released", proof)
            self.assertEqual(ended, [True])

    def test_quality_preflight_stops_before_authorization_and_rechecks_remaining_budget(self):
        h = self.host
        h.quality_timeout = 1500
        h.sandbox = None
        h.quality_request = {"spec": {"environment_sha256": digest(h.image)}}
        job = dict(plan=self.plan, performance=dict(observation={}))
        contract = dict(plan_sha256=digest(self.plan), pending={"humaneval": "missing_sandbox"})
        check = dict(
            feasible=False,
            status="capacity_exceeded",
            pending=contract["pending"],
            request_sha256=digest(h.quality_request),
            timeout_s=h.quality_timeout,
            estimated_card_ns=200,
            estimated_wall_ns=100,
        )
        h.quality_plans = {digest(self.plan): check}
        h.billing.grant.update(expires_unix_ns=200, limit_ns=300)
        h.billing.assert_released = lambda: dict(settled_card_ns=105)
        with (
            patch.object(public, "freeze", return_value=contract),
            patch.object(public, "collect") as collector,
            patch.object(host.time, "time_ns", return_value=100),
        ):

            def blocked(reason):
                panel = h.public_quality(job, {}, self.root, write=True)
                self.assertEqual(panel["reason"], reason)
                self.assertEqual(panel["pending"], contract["pending"])
                self.assertFalse(panel["public_quality_pass"] or panel["veto"] or panel["passed"])
                self.assertFalse((self.root / "public").exists())
                collector.assert_not_called()

            blocked("capacity_exceeded")
            check.update(feasible=True, status="ready_subset")
            blocked("authorization_window")
            h.billing.grant["expires_unix_ns"] += 1
            blocked("insufficient_card_time")
            h.billing.grant["limit_ns"] += 5
            self.assertIsNone(h._quality_admission(contract, h.quality_request)[1])
            h.quality_timeout += 1
            with self.assertRaisesRegex(ValueError, "changed public quality preflight"):
                h.public_quality(job, {}, self.root, write=True)

    def test_replay_needs_environment_and_independent_result_pin(self):
        h = self.host
        h.sandbox = None
        h.quality_request = {"spec": {"environment_sha256": digest(h.image)}}
        job = dict(plan=self.plan, performance=dict(observation={}))
        contract = dict(treatment=self.treatment)
        pin = digest(contract)
        folder = self.root / "public" / pin
        folder.mkdir(parents=True)
        (folder / "started").write_text(pin)
        record = dict(quality=dict(contract_sha256=pin, public_quality_pass=False, veto=False))
        path = folder / "result.json"

        def store():
            path.write_text(json.dumps(dict(record=record, sha256=digest(record))))

        def read():
            return h.public_quality(job, {}, self.root, write=False)

        store()
        with patch.object(public, "freeze", return_value=contract):
            with self.assertRaisesRegex(ValueError, "drift"):
                read()
            (self.root / ("quality-" + pin + ".sha256")).write_text(digest(record))
            self.assertFalse(read()["public_quality_pass"])
            record["quality"]["public_quality_pass"] = True
            store()
            with self.assertRaisesRegex(ValueError, "drift"):
                read()
            h.quality_request["spec"]["environment_sha256"] = digest("different")
            with self.assertRaisesRegex(ValueError, "environment"):
                read()


if __name__ == "__main__":
    unittest.main()
