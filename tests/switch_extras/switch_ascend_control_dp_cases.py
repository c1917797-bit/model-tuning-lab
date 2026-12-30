"""Coordinated source comparisons on the fixed workload. No hardware access."""

from copy import deepcopy
import sys
from unittest.mock import patch
import unittest

import switch_ascend_control_bundle_cases as fx

with patch.object(sys, "path", [fx.inventory.SCRIPTS, *sys.path]):
    import switch_ascend_control_resume as resume

bundle, control, pick = fx.bundle, fx.control, fx.pick


class CoordinatedSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Fixture(fx.Bundle):
            _class_cleanups = []

        cls.fixture = Fixture
        cls.addClassCleanup(Fixture.doClassCleanups)
        Fixture.setUpClass()

    def setUp(self):
        f = self.fixture()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.f = f
        self.old = f.draft["old"]
        self.case = f.draft["case"]
        self.screen = f.draft["capacity"]["old"]
        self.tokens = f.pair.tokens["old"]
        self.addCleanup(f.pair.engine.assert_not_called)

    def test_explicit_mode_filters_candidates_without_loosening_child_scheduler(self):
        screen = deepcopy(self.screen)
        base = self.old["baseline"]
        separate = dict(base, tp=2, dp=2)
        pipeline = dict(base, tp=1, pp=2, dp=2)
        configs = [
            dict(base, prefill_chunk=512),
            separate,
            pipeline,
            dict(separate, prefill_chunk=base["max_model_len"] + 1),
            dict(separate, kv_cache_gib=8),
        ]
        costs = [deepcopy(screen["baseline_estimate"]) for _ in configs]
        costs[-1]["feasible"] = False
        screen.update(candidates=configs, estimates=costs)
        prior = deepcopy(screen)
        ordinary = pick.propose(self.old, screen, self.tokens)
        self.assertEqual(ordinary["selected"]["dp"], 1)
        choices = pick.propose(self.old, screen, self.tokens, coordinated_dp=True)
        self.assertEqual(screen, prior)
        self.assertEqual(
            {fx.digest(c["config"]) for c in choices["candidates"]},
            {fx.digest(separate), fx.digest(pipeline)},
        )
        self.assertEqual(choices["selected"]["dp"], 2)
        reasons = {e["config_sha256"]: e["reasons"] for e in choices["deferred"]}
        self.assertIn("prefill_threshold_context", reasons[fx.digest(configs[3])])
        self.assertIn("capacity", reasons[fx.digest(configs[-1])])
        screen.update(candidates=configs[:1], estimates=costs[:1])
        self.assertIsNone(
            pick.propose(self.old, screen, self.tokens, coordinated_dp=True)["selected"]
        )

    def test_wrong_framework_or_pretagged_inputs_cannot_opt_in(self):
        for key in ("architecture", "framework"):
            altered = deepcopy(self.old)
            altered["model"][key] = "unsupported"
            with self.subTest(key=key), self.assertRaises(ValueError):
                pick.propose(altered, self.screen, self.tokens, coordinated_dp=True)
        for value in (1, "true", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                control.control_case(self.case, self.old, coordinated_dp=value)
        for case, old in (
            (dict(self.case, coordinated_dp=True), self.old),
            (self.case, dict(self.old, coordinated_dp=True)),
        ):
            with self.assertRaises(ValueError):
                control.control_case(case, old)
        other = deepcopy(self.old)
        other["baseline"].update(tp=2, dp=2)
        with self.assertRaises(ValueError):
            control.control_case(self.case, other, coordinated_dp=True)

    def test_control_recomputes_ordered_capacity_before_selection_pricing_and_replay(self):
        f = self.f
        draft = deepcopy(f.draft)
        old = draft["old"]
        cfg = dict(old["baseline"], tp=2, dp=2, max_num_batched_tokens=2048)
        old["space"] = {k: [v] for k, v in cfg.items()}
        pair = f.pair
        report = dict(
            manifests=draft["auxiliary_reference"]["manifests"],
            architectures={
                k: bundle.onboard.switch_arch.inspect_config(p) for k, p in pair.roots.items()
            },
        )
        for tokens in pair.tokens.values():
            for i, row in enumerate(tokens["requests"].values()):
                row["input_tokens"] = 900 if i < 2 else 100
        draft["capacity"] = bundle.onboard._capacity(
            pair.roots, report, old, self.case, pair.tokens
        )
        # A plain draft has no route proof, even for the same DP and tokenizer.
        self.assertEqual(draft["capacity"]["old"]["rejected"]["fixed_token_budget"], 1)
        inputs = dict(f.inputs, draft=draft, expected_draft_sha256=fx.digest(draft))

        def encode(root, profile, ref, side, cohort, slots, settings, caps):
            for group in slots:
                for i, row in enumerate(group):
                    row["input_tokens"] = 900 if i < 2 else 100

        with patch.object(control.calibration.screen_check, "encode", side_effect=encode):
            output = bundle.prepare(
                **inputs, **f.approved, hardware_sha256=f.hardware, coordinated_dp=True
            )
        self.assertEqual(output["choices"]["source"]["selected"], cfg)
        plan = output["plan"]
        capacity = plan["preflight"]["capacity"]
        self.assertNotIn("round_robin_arm", capacity[control.NATIVE])
        report = capacity[control.TREATMENT]
        self.assertEqual(report["round_robin_arm"], control.TREATMENT)
        self.assertEqual(report["batches"][-1]["worst_prefill"]["first_prefill_tokens"], 1600)
        slots = output["contracts"][control.TREATMENT]["slots"]
        checks = control.calibration.screen_check
        self.assertFalse(checks.fits(cfg, True, slots, [16] * 4))
        skew = deepcopy(slots)
        skew[-1][1], skew[-1][2] = skew[-1][2], skew[-1][1]
        self.assertFalse(checks.fits(cfg, True, skew, [16] * 4, routed_dp=2))
        control.prep.check(plan, execution=True)
        altered = deepcopy(plan)
        altered["preflight"]["profiles"]["new"].pop("coordinated_dp")
        with self.assertRaisesRegex(ValueError, "drift"):
            control.prep.check(altered, execution=True)

    def test_bundle_rebuilds_coordinated_control_only_after_review(self):
        f = self.f
        pending = bundle.prepare(**f.inputs, coordinated_dp=True)
        self.assertNotIn("contracts", pending)
        self.assertTrue(pending["cohort"]["case"]["coordinated_dp"])
        self.assertEqual(pending["choices"]["source"]["selected"]["dp"], 2)
        self.assertEqual(pending["choices"]["target"], f.draft["target_control"])
        self.assertNotIn("coordinated_dp", self.old)
        self.assertNotIn("coordinated_dp", self.case)
        reviewed = bundle.prepare(
            **f.inputs, **f.approved, hardware_sha256=f.hardware, coordinated_dp=True
        )
        self.assertEqual(reviewed["action"], "review_calibrations")
        self.assertEqual(reviewed["choices"], pending["choices"])
        self.assertEqual(reviewed["cohort_sha256"], pending["cohort_sha256"])
        plan = reviewed["plan"]
        self.assertTrue(plan["preflight"]["profiles"]["new"]["coordinated_dp"])
        cfg = reviewed["choices"]["source"]["selected"]
        self.assertEqual(plan["preflight"]["profiles"]["configs"][control.TREATMENT], cfg)
        opts = dict(
            **f.pair.roots,
            case=self.case,
            old=self.old,
            hardware_sha256=f.hardware,
            image=reviewed["image"],
            archive_sha256=reviewed["archive_sha256"],
            auxiliary_layouts=reviewed["auxiliary_layouts"],
        )
        with self.assertRaises(ValueError):
            control.prepare(**opts, config=cfg)
        with self.assertRaises(ValueError):
            control.prepare(
                **opts, coordinated_dp=True, config=f.draft["source_control"]["selected"]
            )
        for name, contract in reviewed["contracts"].items():
            arm = plan["arms"][name]
            coordinated = name == control.TREATMENT
            self.assertIs(contract.get("coordinated_dp", False), coordinated)
            self.assertEqual(contract["config"]["dp"], 2 if coordinated else 1)
            self.assertEqual(contract["arm"]["devices"], arm["devices"])
            self.assertEqual(contract["arm"]["runtime_sha256"], arm["runtime_sha256"])
            self.assertEqual(fx.digest(contract), reviewed["contract_sha256"][name])
            prepare = dict(
                name=name,
                old=self.case,
                image=reviewed["image"],
                hardware_sha256=f.hardware,
                archive_sha256=reviewed["archive_sha256"],
                expected_cohort_sha256=reviewed["cohort_sha256"],
                config=cfg if coordinated else None,
            )
            launch = (f.pair.roots["source"], reviewed["cohort"])
            fresh = control.calibration.prepare(*launch, **prepare, coordinated_dp=coordinated)
            self.assertEqual(fx.digest(fresh), reviewed["contract_sha256"][name])
            with self.assertRaisesRegex(ValueError, "replica mode"):
                control.calibration.prepare(*launch, **prepare, coordinated_dp=not coordinated)
        self._check_resume(reviewed)
        self._check_quote_identity(reviewed)

    def _check_resume(self, reviewed):
        opts = dict(limit_card_ns=10**14, results={}, result_pins={})
        report = resume.assess(reviewed, expected_bundle_sha256=fx.digest(reviewed), **opts)
        self.assertEqual(report["missing"], list(control.pricing.ARMS))
        self.assertFalse(report["device_requested"])
        for name in control.pricing.ARMS:
            altered = deepcopy(reviewed)
            contract = altered["contracts"][name]
            contract["coordinated_dp"] = name == control.NATIVE
            altered["contract_sha256"][name] = fx.digest(contract)
            with self.subTest(arm=name), self.assertRaisesRegex(ValueError, "lineage"):
                resume.assess(altered, expected_bundle_sha256=fx.digest(altered), **opts)

    def _check_quote_identity(self, reviewed):
        results = {k: dict(contract=deepcopy(v)) for k, v in reviewed["contracts"].items()}
        selection = dict(
            reviewer_sha256=fx.digest("review"),
            plan_sha256=reviewed["plan_sha256"],
            cohort_sha256=reviewed["cohort_sha256"],
            captures={
                name: dict(contract_sha256=fx.digest(r["contract"]), result_sha256=fx.digest(r))
                for name, r in results.items()
            },
        )
        with patch.object(control.calibration, "rates", return_value=[]):
            results[control.TREATMENT]["contract"]["coordinated_dp"] = False
            with self.assertRaisesRegex(ValueError, "different source calibration"):
                control._rates(
                    reviewed["plan"],
                    results,
                    selection,
                    fx.digest(selection),
                    reviewed["image"],
                    reviewed["archive_sha256"],
                )
