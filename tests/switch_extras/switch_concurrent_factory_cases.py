"""Admission and inert serving handles only. No process, socket or hardware."""

from copy import deepcopy
import json
import os
import sys
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import switch_ascend_host_cases as fixture

with patch.object(sys, "path", [fixture.SCRIPTS, *sys.path]):
    import switch_concurrent_process as process

host = fixture.host
dispatch = host.concurrent_dispatch
digest = host.digest


def treatment():
    raise AssertionError("an inert handle cannot activate a patch")


class Factory(unittest.TestCase):
    def setUp(self):
        setup = fixture.Host()
        setup.setUp()
        self.addCleanup(setup.doCleanups)
        h, plan = setup.host, setup.plan
        self.h = h
        h.physical, h.visible = "3,4,5", "2,0"
        h.billing.grant.update(scope="ascend", resources=[5, 3])
        h.patch, h.patch_pin = treatment, digest("patch")
        for root in h.roots.values():
            for name in ("config.json", "tokenizer.json", "shard.safetensors"):
                (root / name).write_bytes(b"fixture")
        h.snapshots = {key: host._snapshot(root) for key, root in h.roots.items()}
        plan["max_tokens"] = 16
        plan["arms"]["new_optimized"]["runtime_sha256"] = host.candidate_identity(
            h.image, h.package_sha256, setup.treatment, True, h.patch_pin
        )
        cfg = plan["preflight"]["profiles"]["configs"]
        plan["preflight"]["settings_sha256"] = {
            key: host.prep.settings(value, True) for key, value in cfg.items()
        }
        h.bind_plan(plan, h.patch_pin)
        self.plan = plan
        source = dict(version="0.30.0", sources={"fixture": True})
        self.review = dict(
            stop_ids=dict(old=[91, 93], new=[91, 93]),
            plan_sha256=digest(plan),
            patch_sha256=h.patch_pin,
            scope="ascend",
            aliases={},
            sessions=48,
            session_s=42,
            cleanup_s=4,
            timeout_s=6,
            source=source,
        )
        for name, role in host.prep.ROLES.items():
            path = str(h.roots[host.prep.SIDES[role]])
            self.review["aliases"][name] = digest(
                dict(id=path, root=path, parent=None, max_model_len=cfg[name]["max_model_len"])
            )
        grant = dict(
            h.billing.grant,
            schema="switch-ascend-grant/v1",
            allocation_sha256=digest("child"),
            limit_ns=10**13,
            expires_unix_ns=time.time_ns() + 120 * 10**9,
            review_sha256=digest(self.review),
        )
        self.meter = NS(grant=grant, pin=digest(grant), guard=Mock())
        self.session = Mock(wraps=process.Session)
        for stub in (
            patch.dict(
                os.environ, ASCEND_VISIBLE_DEVICES=h.physical, ASCEND_RT_VISIBLE_DEVICES=h.visible
            ),
            patch.object(host.launch, "audit_image", return_value=deepcopy(h.image)),
            patch.object(dispatch.online.sources, "inventory", return_value=deepcopy(source)),
            patch.object(process.Session, "start", side_effect=AssertionError),
            patch.object(process, "Session", self.session),
        ):
            stub.start()
            self.addCleanup(stub.stop)

    def make(self):
        return dispatch._builtin(self.h, self.plan, self.review, self.meter)

    def issue(self, name):
        m = self.meter
        m.active = dict(purpose=dispatch.online.PURPOSE, grant_sha256=m.pin, start_ns=13)
        arm = self.plan["arms"][name]
        sid = dispatch.online.sample_id(digest(arm), "benchmark", digest(m.active))
        return name, sid, m.active["start_ns"] + self.review["session_s"] * 10**9

    def test_inert_handles_bind_the_exact_three_arms_and_only_patch_the_candidate(self):
        create = self.make()
        self.session.assert_not_called()
        for name, role in host.prep.ROLES.items():
            args = self.issue(name)
            handle = create(*args)
            self.assertIsNone(handle.proc)
            self.assertIsNone(handle.base_url)
            spec = handle.spec
            self.assertEqual(spec["stop_ids"], [91, 93])
            side = host.prep.SIDES[role]
            self.assertEqual(json.loads(json.dumps(spec)), spec)
            self.assertEqual(spec["arm"], self.plan["arms"][name])
            self.assertEqual(spec["sample_sha256"], args[1])
            self.assertEqual(spec["snapshot_sha256"], self.h.snapshots[side])
            self.assertEqual(spec["model"], str(self.h.roots[side]))
            self.assertEqual(spec["model_path"], spec["model"])
            self.assertEqual(spec["resources"], [5, 3])
            self.assertEqual(handle.hard, args[2])
            active = name == "new_optimized"
            self.assertIs(handle.patch, treatment if active else None)
            self.assertEqual(spec["patch_sha256"], self.h.patch_pin if active else None)

    def test_configuration_only_candidate_uses_the_unpatched_runtime(self):
        h = self.h
        h.patch = h.patch_pin = self.review["patch_sha256"] = None
        cfg = self.plan["preflight"]["profiles"]["configs"]["new_optimized"]
        self.plan["arms"]["new_optimized"]["runtime_sha256"] = host.candidate_identity(
            h.image, h.package_sha256, cfg, True
        )
        h.bind_plan(self.plan, None)
        self.review["plan_sha256"] = h.plan_pin
        self.meter.grant["review_sha256"] = digest(self.review)
        self.meter.pin = digest(self.meter.grant)
        handle = self.make()(*self.issue("new_optimized"))
        self.assertIsNone(handle.patch)
        self.assertIsNone(handle.spec["patch_sha256"])

    def test_incomplete_generation_stops_block_before_first_activation(self):
        self.review["stop_ids"]["old"] = [91]
        self.meter.grant["review_sha256"] = digest(self.review)
        self.meter.pin = digest(self.meter.grant)
        with self.assertRaisesRegex(ValueError, "stop IDs"):
            self.make()
        self.session.assert_not_called()

    def test_unavailable_later_arm_blocks_the_entire_matrix(self):
        self.plan["preflight"]["profiles"]["configs"]["old_best"].update(dp=2, tp=1)
        self.h.plan = deepcopy(self.plan)
        self.review["plan_sha256"] = self.h.plan_pin = digest(self.plan)
        self.meter.grant["review_sha256"] = digest(self.review)
        self.meter.pin = digest(self.meter.grant)
        with self.assertRaisesRegex(ValueError, "dp|replica"):
            self.make()
        self.session.assert_not_called()

    def test_drift_or_wrong_authorization_never_builds_a_handle(self):
        for target, key, value in (
            (os.environ, "ASCEND_RT_VISIBLE_DEVICES", "0,2"),
            (self.h.snapshots, "source", digest("replacement")),
            (self.h.image, "changed", True),
            (self.review, "patch_sha256", None),
        ):
            with patch.dict(target, {key: value}), self.assertRaises(ValueError):
                self.make()
        create = self.make()
        name, sid, hard = self.issue("new_native")
        for args in ((name, sid, hard + 1), (name, digest("other"), hard), ("old_best", sid, hard)):
            with self.assertRaises(ValueError):
                create(*args)
        self.session.assert_not_called()

    def test_cpu_cannot_default_to_a_serving_process(self):
        self.meter.grant["scope"] = "cpu_test"
        self.meter.pin = digest(self.meter.grant)
        with self.assertRaises(ValueError):
            self.make()
        self.session.assert_not_called()

    def test_bad_last_alias_or_non_spawnable_patch_stops_before_first_handle(self):
        self.h.patch = lambda: None
        with self.assertRaisesRegex(ValueError, "spawned"):
            self.make()
        self.h.patch = treatment
        self.review["aliases"]["old_best"] = digest("different alias")
        self.meter.grant["review_sha256"] = digest(self.review)
        self.meter.pin = digest(self.meter.grant)
        with self.assertRaisesRegex(ValueError, "alias"):
            self.make()
        self.session.assert_not_called()

    def test_dispatch_selects_builtin_only_for_explicit_ascend_writes(self):
        h, meter = self.h, self.meter
        parent = h.billing
        parent.folder, parent.index, parent.state = parent.root, 0, {}
        parent.clock_sha256 = meter.clock_sha256 = digest("clock")
        parent.assert_released = lambda: dict(head_sha256=digest("fixed"))
        parent.guard = Mock()
        meter.assert_released = lambda: dict(head_sha256=None)
        manifest = dict(clock_sha256=parent.clock_sha256, leases=[dict(end_ns=1)])
        parent.check_concurrent = lambda *_: (manifest, self.review)
        h.concurrent = dict(
            grant=meter.grant,
            grant_sha256=meter.pin,
            factory=None,
            approve=Mock(),
            head_sha256=None,
            sessions=1,
        )
        result = dict(plan=self.plan)
        # Stop exactly at the existing supervisor boundary, before any lease or launch.
        with (
            patch.object(dispatch, "_fixed", return_value=manifest),
            patch.object(dispatch.leases, "Meter", return_value=meter) as allocator,
            patch.object(dispatch.service, "run", side_effect=StopIteration) as run,
        ):
            self.assertIsNone(h.advance_concurrent(result, write=False))
            allocator.assert_not_called()
            with self.assertRaises(StopIteration):
                h.advance_concurrent(result, write=True)
            create = run.call_args.kwargs["factory"]
            self.assertIsNone(create(*self.issue("new_native")).proc)
            cpu = dict(meter.grant, scope="cpu_test")
            h.concurrent.update(grant=cpu, grant_sha256=digest(cpu))
            with self.assertRaisesRegex(ValueError, "serving supervisor"):
                h.advance_concurrent(result, write=True)
            self.assertEqual(allocator.call_count, 1)
            supplied = Mock()
            h.concurrent.update(grant=meter.grant, grant_sha256=meter.pin, factory=supplied)
            with (
                patch.object(h, "concurrent_specs", side_effect=AssertionError),
                self.assertRaises(StopIteration),
            ):
                h.advance_concurrent(result, write=True)
            self.assertIs(run.call_args.kwargs["factory"], supplied)
