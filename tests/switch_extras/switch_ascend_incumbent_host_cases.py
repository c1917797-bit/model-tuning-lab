"""Admission and metered dispatch of the independently selected old model. CPU only."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import switch_ascend_host_cases as fx

host, digest = fx.host, fx.digest


class Handoff(unittest.TestCase):
    def setUp(self):
        fixture = fx.Host()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        h = self.h = fixture.host
        self.plan = fixture.plan
        profiles = self.plan["preflight"]["profiles"]
        cfg = self.cfg = dict(profiles["configs"]["old_best"], dp=2, tp=1)
        profiles["configs"]["old_best"] = cfg
        old = profiles["old"] = dict(
            model=dict(architecture="qwen3_5"),
            coordinated_dp=True,
            baseline=deepcopy(cfg),
        )
        self.old = old
        h.coordinated_dp = True
        h.replica_arm = "old_best"
        h.physical = h.visible = "0,1"
        h.timeout = 20
        h.snapshots = {}
        for role, root in h.roots.items():
            for n in ("config.json", "tokenizer.json", "fixture.safetensors"):
                (root / n).write_bytes(b"cpu")
            h.snapshots[role] = host._snapshot(root)
        review = dict(
            old=deepcopy(old),
            old_best=dict(evidence_sha256=digest("original")),
            hardware_sha256=h.billing.grant["hardware_sha256"],
        )
        h.inputs = dict(case=h.case, review=review, review_sha256=digest(review))
        h.billing.grant.update(review_sha256=digest(review), resources=[0, 1])
        h.billing.guard = lambda: None
        h.billing.pin = digest(h.billing.grant)
        self.lease()

    def lease(self, purpose="benchmark", phase="comparison"):
        h = self.h
        h.billing.action = purpose
        req = h.billing.request = dict(
            plan_sha256=digest(self.plan),
            section=[phase, "batches"],
            review_sha256=h.inputs["review_sha256"],
        )
        h.billing.active = dict(
            purpose=purpose, request_sha256=digest(req), grant_sha256=h.billing.pin
        )

    def test_winner_isolated_from_target_screen_and_quality(self):
        h = self.h
        h.bind_plan(self.plan, None)
        with patch.object(host, "_launch") as launch:
            for purpose in ("benchmark", "quality"):
                self.lease(purpose)
                h.start("old_best", self.cfg, True)
                kw = launch.call_args.kwargs
                self.assertIs(kw["coordinated_dp"], True)
                self.assertEqual(kw["root"], h.roots["source"])
                self.assertEqual(kw["options"]["data_parallel_size"], 2)
            self.lease("screen", "front")
            h.start("new_native", self.plan["preflight"]["profiles"]["configs"]["new_native"], True)
            self.assertIs(launch.call_args.kwargs["coordinated_dp"], False)
            self.assertEqual(launch.call_args.kwargs["root"], h.roots["target"])

    def test_no_borrowed_or_unapproved_launch(self):
        h = self.h
        h.bind_plan(self.plan, None)
        with patch.object(host, "_launch") as launch:
            for purpose, phase, role, cfg, chunk in (
                ("screen", "front", "old_best", self.cfg, True),
                ("benchmark", "front", "old_best", self.cfg, True),
                ("benchmark", "comparison", "new_native", self.cfg, True),
                ("benchmark", "comparison", "new_optimized", self.cfg, True),
                ("benchmark", "comparison", "old_best", dict(self.cfg, max_num_seqs=19), True),
                ("benchmark", "comparison", "old_best", dict(self.cfg, tp=2, dp=1), True),
                ("benchmark", "comparison", "old_best", self.cfg, False),
            ):
                self.lease(purpose, phase)
                with (
                    self.subTest(purpose=purpose, role=role, cfg=cfg),
                    self.assertRaises(ValueError),
                ):
                    h.start(role, cfg, chunk)
            for key in ("grant_sha256", "request_sha256"):
                self.lease()
                h.billing.active[key] = digest("other")
                with self.assertRaises(ValueError):
                    h.start("old_best", self.cfg, True)
            self.lease()
            h.plan["arms"]["old_best"]["devices"] = 3
            with self.assertRaises(ValueError):
                h.start("old_best", self.cfg, True)
            launch.assert_not_called()

    def test_wrong_profile_never_binds(self):
        for fault in ("unmarked", "double", "configuration", "target", "cache"):
            plan = deepcopy(self.plan)
            profiles = plan["preflight"]["profiles"]
            if fault == "unmarked":
                del profiles["old"]["coordinated_dp"]
            elif fault == "double":
                profiles["new"]["coordinated_dp"] = True
            elif fault == "configuration":
                profiles["configs"]["old_best"]["kv_cache_gib"] += 1
            elif fault == "target":
                profiles["configs"]["new_native"] = deepcopy(self.cfg)
            else:
                profiles["configs"]["old_best"]["prefix_cache"] = 1
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.h.bind_plan(plan, None)

    def test_runtime_requires_independent_winning_pair_before_dispatch(self):
        h = self.h
        mode = host._replica_arm
        import sys

        with patch.object(sys, "path", [fx.SCRIPTS, *sys.path]):
            import switch_ascend_incumbent as incumbent

            with patch.object(
                incumbent, "verify_incumbent", return_value=digest("original")
            ) as replay:

                def check(active=True, source="pair"):
                    return mode(h.inputs, h.image, h.package_sha256, active, source)

                for enabled, original in ((False, "pair"), (True, None), (1, "pair")):
                    with self.assertRaises(ValueError):
                        check(enabled, original)
                replay.assert_not_called()
                self.assertEqual(check(), "old_best")
                self.assertEqual(replay.call_args.kwargs["expected_sha256"], digest("original"))
                replay.side_effect = ValueError("invalid original")
                with self.assertRaisesRegex(ValueError, "invalid original"):
                    check()
                h.inputs["review"]["old"]["baseline"]["dp"] = 1
                with self.assertRaises(ValueError):
                    check()
