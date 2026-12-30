"""One-rank byte fixtures and real CPU-test accounting. No service data or hardware."""

from copy import deepcopy
import sys
import unittest
from unittest.mock import patch

import switch_ascend_calibration_cases as fx

with patch.object(sys, "path", [fx.SCRIPTS, *sys.path]):
    import switch_arch
    import switch_ascend_control as control
    import switch_ascend_control_resume as resume

cal, digest = fx.calibration, fx.digest


class OneRank(fx.ByteSession):
    def __init__(self, *args):
        super().__init__(*args)
        self.members = self.members[:1]


class PairLedger(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Fixture(fx.Calibration):
            _class_cleanups = []

        cls.addClassCleanup(Fixture.doClassCleanups)
        Fixture.setUpClass()
        fixture = Fixture()
        cls.addClassCleanup(fixture.doCleanups)
        # Reuse the fixture's "new" byte vocabulary as the switch's source.
        case = deepcopy(fixture.options["old"])
        old = deepcopy(fixture.bundle["case"])
        pins = old.pop("checkpoints")
        case["checkpoints"] = dict(source=pins["target"], target=pins["source"])
        for role, profile in (("new", old), ("old", case)):
            profile["baseline"].update(tp=1, dp=1, concurrency=16)
            profile["model"]["layer_types"] = switch_arch.inspect_config(fixture.root / role)[
                "layer_types"
            ]
        config = dict(old["baseline"], prefill_chunk=512)
        cls.image = fixture.options["image"]
        cls.archive = fixture.options["archive_sha256"]
        cls.plan = control.prepare(
            fixture.root / "new",
            fixture.root / "old",
            case=case,
            old=old,
            config=config,
            image=cls.image,
            archive_sha256=cls.archive,
            hardware_sha256=fixture.options["hardware_sha256"],
        )
        fixture.bundle = fx.cohort.build(
            fixture.root / "new",
            [f"x{i:02d}" for i in range(30)],
            case=control.control_case(case, old),
        )
        cls.cohort_pin = digest(fixture.bundle)
        cls.cohort = fixture.bundle
        fixture.options.update(old=case, expected_cohort_sha256=cls.cohort_pin)
        cls.results = {}
        for name in control.pricing.ARMS:
            c = fixture.prepare(name, config=config if name == control.TREATMENT else None)
            fixture.allocation(c)
            grant = dict(fixture.meter.grant, resources=[2], allocation_sha256=digest(name))
            fixture.meter = cal.Meter(fixture.meter.root, grant=grant, grant_sha256=digest(grant))
            with patch.object(fx, "ByteSession", OneRank):
                result, _ = fixture.sample(c)
            cls.results[name] = result

    def draft(self, captures):
        approval = dict(
            reviewer_sha256=digest("fixture only"),
            plan_sha256=digest(self.plan),
            cohort_sha256=self.cohort_pin,
            captures={
                k: dict(contract_sha256=digest(v["contract"]), result_sha256=digest(v))
                for k, v in captures.items()
            },
        )
        return control.draft(
            self.plan,
            results=captures,
            selection=approval,
            selection_sha256=digest(approval),
            image=self.image,
            archive_sha256=self.archive,
        )

    def test_cpu_owners_and_grant_bound_to_original_journals(self):
        for result in self.results.values():
            self.assertEqual(result["grant"]["scope"], "cpu_test")
            cal._settlement(result)
        with self.assertRaisesRegex(ValueError, "Ascend calibration"):
            self.draft(self.results)

        # Only the test adapter consumes CPU rates. Keep the ordinary draft,
        # pairing, charge and Rank replay checks intact.
        def cpu_rates(result, *, expected_sha256, expected_contract_sha256):
            self.assertEqual(digest(result), expected_sha256)
            self.assertEqual(digest(result["contract"]), expected_contract_sha256)
            self.assertEqual(result["settlement"]["scope"], "cpu_test")
            cal._settlement(result)
            return cal._rates(result["original"], result["lease"], result["contract"])

        with patch.object(cal, "rates", side_effect=cpu_rates):
            job = self.draft(self.results)
            self.assertFalse(job["device_requested"])
            self.assertGreater(job["estimated_card_ns"], 0)
            for section, key in (
                ("settlement", "head_sha256"),
                ("settlement", "allocation_sha256"),
                ("owner", "request_sha256"),
                ("grant", "review_sha256"),
                ("grant", "allocation_sha256"),
                ("lease", "lease_sha256"),
            ):
                bad = deepcopy(self.results)
                bad[control.TREATMENT][section][key] = digest("another receipt")
                with self.subTest(field=key), self.assertRaises(ValueError):
                    self.draft(bad)
            bad = deepcopy(self.results)
            bad[control.TREATMENT]["approval_sha256"] = bad[control.NATIVE]["approval_sha256"]
            with self.assertRaisesRegex(ValueError, "authorization"):
                self.draft(bad)

    def test_disjoint_charges_and_formal_allocation(self):
        first, second = list(self.results.values())
        clock = first["lease"]["clock_sha256"]
        spent = sum(row["settlement"]["settled_card_ns"] for row in (first, second))
        fresh = dict(first["grant"], allocation_sha256=digest("fresh"))
        self.assertEqual(
            cal.check_allocations([second, first], grant=fresh, clock_sha256=clock), spent
        )
        for grant, origin in (
            (first["grant"], clock),
            (dict(fresh, resources=[4]), clock),
            (fresh, digest("new boot")),
        ):
            with self.assertRaises(ValueError):
                cal.check_allocations([first, second], grant=grant, clock_sha256=origin)
        with self.assertRaisesRegex(ValueError, "repeated calibration"):
            cal.check_allocations([first, first])
        overlap = deepcopy(second)
        overlap["lease"]["start_ns"] = first["lease"]["end_ns"] - 1
        with self.assertRaisesRegex(ValueError, "overlapping"):
            cal.check_allocations([first, overlap])

    def test_old_incomplete_receipts_and_unrelated_settlement_head_block(self):
        result = deepcopy(self.results[control.NATIVE])
        for key in ("settled_card_ns", "overrun_card_ns", "settlements", "pending"):
            altered = deepcopy(result)
            altered["settlement"][key] += 1
            with self.subTest(field=key), self.assertRaises(ValueError):
                cal._settlement(altered)
        for key in ("owner", "grant", "approval_sha256"):
            partial = dict(result)
            partial.pop(key)
            with self.subTest(field=key), self.assertRaises(ValueError):
                cal._settlement(partial)
        for key in ("clock_sha256", "hardware_sha256", "release_sha256"):
            changed = deepcopy(result)
            changed["lease"][key] = digest("drift")
            with self.subTest(field=key), self.assertRaises(ValueError):
                cal._settlement(changed)

    def _package(self):
        contracts = {k: r["contract"] for k, r in self.results.items()}
        return dict(
            schema="switch-ascend-control-bundle/v1",
            action="review_calibrations",
            source_sha256=resume.script_id("switch_ascend_control_bundle.py"),
            plan=self.plan,
            plan_sha256=digest(self.plan),
            cohort=self.cohort,
            cohort_sha256=self.cohort_pin,
            image=self.image,
            archive_sha256=self.archive,
            hardware_sha256=self.plan["arms"][control.NATIVE]["hardware_sha256"],
            layout_review_sha256=digest("unit only"),
            auxiliary_layouts={},
            contracts=contracts,
            contract_sha256={k: digest(c) for k, c in contracts.items()},
        )

    def test_resume_rejects_unpinned_partial_and_cpu_results(self):
        bundle = self._package()
        args = dict(
            expected_bundle_sha256=digest(bundle), limit_card_ns=10**14, results={}, result_pins={}
        )
        self.assertEqual(resume.assess(bundle, **args)["missing"], list(control.pricing.ARMS))
        args["results"][control.NATIVE] = self.results[control.NATIVE]
        with self.assertRaisesRegex(ValueError, "receipt identities"):
            resume.assess(bundle, **args)
        args["result_pins"][control.NATIVE] = digest(self.results[control.NATIVE])
        with self.assertRaisesRegex(ValueError, "Ascend calibration"):
            resume.assess(bundle, **args)
        bundle["plan_sha256"] = digest("different")
        with self.assertRaisesRegex(ValueError, "pinned control"):
            resume.assess(bundle, **args)

    def test_pair_resume_under_one_ceiling_and_exact_grant(self):
        def cpu_rates(result, *, expected_sha256, expected_contract_sha256):
            self.assertEqual(digest(result), expected_sha256)
            self.assertEqual(digest(result["contract"]), expected_contract_sha256)
            self.assertEqual(result["grant"]["scope"], "cpu_test")
            cal._settlement(result)
            return cal._rates(result["original"], result["lease"], result["contract"])

        bundle = self._package()
        args = dict(
            expected_bundle_sha256=digest(bundle), limit_card_ns=10**17, results={}, result_pins={}
        )
        with (
            patch.object(cal, "rates", side_effect=cpu_rates),
            patch.object(resume.runner, "run") as launch,
        ):
            paid = 0
            for name in control.pricing.ARMS:
                row = self.results[name]
                args["results"][name] = row
                args["result_pins"][name] = digest(row)
                paid += row["settlement"]["settled_card_ns"]
                report = resume.assess(bundle, **args)
                self.assertEqual(report["calibration_card_ns"], paid)
                if name == control.NATIVE:
                    self.assertEqual(report["missing"], [control.TREATMENT])
                    self.assertEqual(report["action"], "check_missing_receipts")
                    self.assertNotIn("subject", report)
            self.assertEqual(report["action"], "review_captures")
            selection = dict(report["subject"], reviewer_sha256=digest("unit review"))
            args.update(selection=selection, selection_sha256=digest(selection))
            funded = resume.assess(bundle, **args)
            needed = paid + funded["job"]["estimated_card_ns"]
            self.assertEqual(funded["estimated_total_card_ns"], needed)
            args["limit_card_ns"] = needed - 1
            limited = resume.assess(bundle, **args)
            self.assertEqual(limited["action"], "stop_budget")
            self.assertEqual(limited["shortfall_ns"], 1)
            self.assertNotIn("job", limited)
            args.update(
                limit_card_ns=needed, bundle=bundle, shared=None, archive=None, approve=None
            )
            grant = dict(review_sha256=funded["job_sha256"], limit_ns=needed - paid + 1)
            with self.assertRaisesRegex(ValueError, "remaining allowance"):
                resume.run(None, None, None, grant=grant, grant_sha256=digest(grant), **args)
            launch.assert_not_called()
            grant["limit_ns"] -= 1
            resume.run(None, None, None, grant=grant, grant_sha256=digest(grant), **args)
            launch.assert_called_once()
            forwarded = launch.call_args.kwargs
            self.assertEqual(
                control.control_case(forwarded["case"], forwarded["old"]), self.cohort["case"]
            )
            self.assertEqual(forwarded["config"], bundle["contracts"][control.TREATMENT]["config"])
