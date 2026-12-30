"""Private tiny snapshots and example rates. No engine launch or scored result."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import switch_ascend_review_cases as inventory
import switch_rewrite_task_cases as tasks

with patch.object(sys, "path", [inventory.SCRIPTS, *sys.path]):
    import switch_ascend_control_run as runner
    from switch_trial import digest

control, pricing, budget = runner.control, runner.pricing, runner.budget


def _price(plan):
    return dict(
        schema=pricing.PRICE,
        plan_sha256=digest(plan),
        selection_sha256=digest("illustrative two-arm selection"),
        arms={
            name: dict(
                arm_sha256=digest(plan["arms"][name]),
                settings_sha256=plan["preflight"]["settings_sha256"][name],
                batches=inventory._rates(i),
            )
            for i, name in enumerate(pricing.ARMS)
        },
    )


class SourceControl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class FixtureReview(inventory.Review):
            _class_cleanups = []

        cls.addClassCleanup(FixtureReview.doClassCleanups)
        FixtureReview.setUpClass()
        cls.options = {
            k: deepcopy(FixtureReview.base[k])
            for k in ("case", "old", "image", "archive_sha256", "hardware_sha256")
        }
        cls.roots = FixtureReview.root / "old", FixtureReview.root / "new"
        cls.config = dict(cls.options["old"]["baseline"], prefill_chunk=512)
        with patch.object(runner.host.launch, "Engine") as blocked:
            cls.plan = control.prepare(*cls.roots, config=cls.config, **cls.options)
            blocked.assert_not_called()
        cls.price = _price(cls.plan)

    def test_source_controls_and_different_unexecuted_anchor(self):
        plan = self.plan
        profile = plan["preflight"]["profiles"]["new"]
        self.assertEqual(profile, control.control_case(self.options["case"], self.options["old"]))
        self.assertNotIn("control_study", self.options["old"])
        for arm in pricing.ARMS:
            self.assertEqual(
                plan["arms"][arm]["model_sha256"],
                self.options["case"]["checkpoints"]["source"]["weights_sha256"],
            )
        self.assertNotIn("old_best", self.price["arms"])
        with self.assertRaisesRegex(ValueError, "same effective"):
            control.prepare(
                *self.roots,
                config=dict(self.options["old"]["baseline"], concurrency=33),
                **self.options,
            )
        with self.assertRaisesRegex(ValueError, "different source or target bytes"):
            control.prepare(*reversed(self.roots), config=self.config, **self.options)

    def test_only_two_sections_are_charged_and_funded(self):
        estimate = pricing.estimate(self.plan, self.price)
        expected = sum(
            sum(b["stages"]["front"][s]["total_ns"] for s in ("batches", "coverage"))
            for b in estimate["batches"]
        )
        self.assertEqual(expected, estimate["total_ns"])
        self.assertGreater(expected, 0)
        self.assertEqual(budget._amounts(estimate)[2:], [0, 0])
        for gap in (0, 1):
            payload = dict(plan=self.plan, price=self.price, limit_ns=expected - gap)
            manifest = tasks.register(payload, expected - gap)
            bill = budget.account(**payload, task_manifest=manifest, task_sha256=digest(manifest))
            self.assertEqual(bill["eligible_for_review"], not gap)
            self.assertEqual(bill["outstanding_ns"], expected)
            self.assertEqual(bill["shortfall_ns"], gap)
            self.assertEqual(bill["next_section"], ["front", "batches"])

    def test_mixed_direction_and_attempted_third_section_rejected(self):
        with self.assertRaisesRegex(ValueError, "no old_best"):
            budget.workload._require_front_checks(
                self.plan,
                dict(front_gate=True),
                dict(combined_output_consistent=True, combined_all_nonempty_stops=True),
            )
        with self.assertRaisesRegex(ValueError, "only source billing"):
            runner._Meter.authorize(
                None, dict(purpose=pricing.PURPOSE, section=list(budget.STEPS[2]))
            )
        with self.assertRaisesRegex(ValueError, "only source pairs"):
            runner._Meter.session(None, None, "old_best", digest(7))
        with self.assertRaisesRegex(ValueError, "only funds two"):
            budget.account(self.plan, self.price, 10**18, receipts=[{}, {}, {}], ledger={})
        with self.assertRaisesRegex(ValueError, "only funds two"):
            budget.account(self.plan, self.price, 10**18, decision={})
        full = deepcopy(self.price)
        full["arms"]["old_best"] = deepcopy(full["arms"][control.NATIVE])
        with self.assertRaisesRegex(ValueError, "two-arm"):
            budget.account(self.plan, full, 10**18)
        with self.assertRaisesRegex(ValueError, "unbound rewrite price"):
            pricing.cost.estimate(self.plan, self.price)
        regular = deepcopy(self.plan)
        p = regular.pop("preflight")
        p["profiles"]["new"].pop("control_study")
        regular["preflight"] = control.prep._build(
            regular, p["profiles"], p["tokens"], p["manifests"]
        )
        with self.assertRaisesRegex(ValueError, "unbound rewrite price"):
            budget.account(regular, _price(regular), 10**18)
        with self.assertRaisesRegex(ValueError, "two standalone"):
            runner.replay(
                regular, {"schema": runner.SCHEMA, "receipts": [{}, {}], "activations": [[], []]}
            )

    def test_complete_source_budget_has_no_third_admission_even_on_success(self):
        check = dict(front_gate=True, output_consistent=True, all_nonempty_stops=True)
        used = dict(total_ns=7, section_checks=[check, check])
        task = dict(reasons=[], shortfall_ns=0, prior_shortfall_ns=0, diagnostic_shortfall_ns=0)
        with (
            patch.object(budget.usage, "verify", return_value=used),
            patch.object(budget.separation, "audit", return_value={}),
            patch.object(budget.variance, "audit", return_value={}),
            patch.object(budget.task, "reconcile", return_value=task),
        ):
            bill = budget.account(self.plan, self.price, 10**18, receipts=[{}, {}], ledger={})
        self.assertEqual(bill["reasons"], ["control_complete"])
        self.assertFalse(bill["eligible_for_review"])
        self.assertIsNone(bill["next_section"])
        self.assertEqual(bill["outstanding_ns"], 0)

    def test_control_originals_never_overlap_repository_or_model_roots(self):
        for root in (*self.roots, budget.workload.ROOT):
            with self.assertRaisesRegex(ValueError, "separate private"):
                runner._storage(root / "private", self.roots)

    def test_unsettled_or_mislabeled_original_cannot_supply_a_winner(self):
        with self.assertRaisesRegex(ValueError, "two standalone"):
            control.incumbent._replay(self.plan, dict(schema=control.incumbent.large.SCHEMA))
        accounting = dict(
            ledger=dict(leases=[]),
            task_manifest={},
            task_sha256=digest(8),
            price=self.price,
            limit_ns=10**18,
        )
        for settlement in (dict(scope="cpu_test"), dict(scope="ascend", pending=True)):
            doc = dict(
                schema=runner.SCHEMA,
                receipts=[{}, {}],
                activations=[[], []],
                accounting=accounting,
                settlement=settlement,
            )
            with self.assertRaisesRegex(ValueError, "fully released"):
                control.incumbent._replay(self.plan, doc)
        with self.assertRaisesRegex(ValueError, "authorized Linux"):
            runner.run(
                *self.roots,
                Path("unused"),
                shared=None,
                grant={"scope": "cpu_test"},
                grant_sha256=None,
                approve=None,
                archive=None,
                release=None,
                config=self.config,
                results={},
                selection={},
                selection_sha256=None,
                **{k: v for k, v in self.options.items() if k in ("case", "old", "archive_sha256")},
            )

    def test_calibration_origin_cannot_be_substituted(self):
        plan = self.plan
        profiles = plan["preflight"]["profiles"]
        original = {}
        for name in pricing.ARMS:
            contract = dict(
                name=name,
                checkpoint=profiles["new"]["checkpoints"]["target"],
                arm=plan["arms"][name],
                cohort_sha256=digest(8),
                case_sha256=digest(profiles["new"]),
                old_sha256=digest(profiles["old"]),
                image_sha256=digest(self.options["image"]),
                archive_sha256=self.options["archive_sha256"],
                config=profiles["configs"][name],
                chunked_prefill=True,
                patch_sha256=None,
                slots=[],
                output_limits=[],
                stop_ids=[],
                scripts={
                    k: control.script_id("switch_" + k + ".py") for k in control.calibration.SCRIPTS
                },
            )
            start = 1 + 10 * len(original)
            original[name] = dict(
                contract=contract,
                grant=dict(resources=[0, 1, 2, 3], hardware_sha256=self.options["hardware_sha256"]),
                approval_sha256=digest([name, "test"]),
                lease=dict(
                    lease_sha256=digest([name, 1]),
                    clock_sha256=digest("boot"),
                    start_ns=start,
                    end_ns=start + 1,
                ),
                settlement=dict(
                    scope="cpu_test", allocation_sha256=digest([name, 2]), settled_card_ns=4
                ),
            )
        selection = dict(
            reviewer_sha256=digest(3),
            cohort_sha256=digest(8),
            plan_sha256=digest(plan),
            captures={
                name: dict(contract_sha256=digest(d["contract"]), result_sha256=digest(d))
                for name, d in original.items()
            },
        )
        args = dict(
            results=original,
            selection=selection,
            selection_sha256=digest(selection),
            image=self.options["image"],
            archive_sha256=self.options["archive_sha256"],
        )
        with patch.object(control.calibration, "rates", return_value=inventory._rates(1)):
            reviewed = control.draft(plan, **args)
            self.assertEqual(reviewed["price"]["arms"].keys(), set(pricing.ARMS))
            self.assertFalse(reviewed["device_requested"])
            original[control.TREATMENT]["contract"]["case_sha256"] = digest(self.options["case"])
            with self.assertRaisesRegex(ValueError, "different source calibration"):
                control.draft(plan, **args)
