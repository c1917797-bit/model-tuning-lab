"""Private CPU fixtures exercise calibration review plumbing, never a service claim."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import switch_ascend_calibration_cases as fx
import switch_ascend_incumbent_cases as baseline

cal = fx.calibration
digest = fx.digest


class Draft(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Fixture(fx.Calibration):
            _class_cleanups = []

        Fixture.setUpClass()
        cls.addClassCleanup(Fixture.doClassCleanups)
        cls.example = Fixture()

    def setUp(self):
        c = self.example
        self.case = c.bundle["case"]
        options = c.options.copy()
        del options["expected_cohort_sha256"]
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        old_file = Path(self.temp.name) / "incumbent"
        self.opts = dict(
            options,
            case=self.case,
            catalog=dict(checkpoints_sha256=digest(self.case["checkpoints"])),
            old_original=old_file,
        )
        self.old_pin = baseline.example(old_file, c.root, self.opts)
        replay = patch.object(baseline.inc, "_replay", return_value=(baseline.inc.NATIVE, {}))
        replay.start()
        self.addCleanup(replay.stop)
        self.results = []
        self.prices = {}
        for name in ("old_best", "new_native", "new_optimized"):
            kwargs = dict(config=c.config) if name == "new_optimized" else {}
            contract = c.prepare(name, **kwargs)
            c.allocation(contract)
            # CPU test allocations are isolated even when the fixture shares a base name.
            result, _ = c.sample(contract)
            self.prices[name] = cal._rates(result["original"], result["lease"], contract)
            self.results.append(result)
        self.selection = dict(
            schema="switch-ascend-calibration-selection/v1",
            reviewer_sha256=digest("fixture reviewer"),
            old_best_evidence_sha256=self.old_pin,
            cohort_sha256=digest(c.bundle),
            remaining_card_ns=128_000_000_007,
            reprofile_s=25,
            captures=[
                dict(contract_sha256=digest(r["contract"]), result_sha256=digest(r))
                for r in self.results
            ],
        )

    def draft(self):
        return cal.draft(
            self.results,
            selection=self.selection,
            selection_sha256=digest(self.selection),
            **self.opts,
        )

    def test_cpu_runs_cannot_supply_review_rates_or_start_linux_calibration(self):
        with self.assertRaisesRegex(ValueError, "Ascend calibration"):
            self.draft()
        c = self.example
        with (
            patch.object(cal.host.launch, "Engine") as blocked,
            self.assertRaisesRegex(ValueError, "authorized Linux"),
        ):
            cal.run(
                c.root / "new",
                c.bundle,
                Path(self.temp.name) / "out",
                shared=self.temp.name,
                grant=c.meter.grant,
                grant_sha256=c.meter.pin,
                approve=digest,
                archive=b"",
                archive_sha256=c.options["archive_sha256"],
                release="0.30.0",
                name="new_native",
                old=c.options["old"],
                expected_cohort_sha256=digest(c.bundle),
            )
        blocked.assert_not_called()

    def test_invalid_layout_stops_before_budget_is_acquired(self):
        # The byte fixture has a single KV head. It cannot be split over TP=2.
        contract = self.results[1]["contract"]
        self.assertEqual(contract["capacity"]["reason"], "tp_sharding")
        self.assertFalse(contract["capacity"]["feasible"])
        from types import SimpleNamespace

        with (
            patch.object(cal.Meter, "begin") as begin,
            self.assertRaisesRegex(ValueError, "unreviewed or previously used"),
        ):
            unavailable = SimpleNamespace(state={"closed": []}, grant={"scope": "ascend"})
            cal._sample(unavailable, self.temp.name, contract, [], self.fail)
        begin.assert_not_called()

    def test_assembly_budget_identity_and_no_cross_model_substitution(self):
        original = digest(self.case)

        # Isolate pure quote assembly behind an explicit test double. No production
        # validator receives fabricated hardware receipts or a changed CPU scope.
        def example(result, **expected):
            return self.prices[result["contract"]["name"]]

        with patch.object(cal, "rates", side_effect=example):
            with self.assertRaisesRegex(ValueError, "repeated calibration allocation"):
                self.draft()
            for i, r in enumerate(self.results):
                r["settlement"]["allocation_sha256"] = digest(["isolated fixture", i])
            doc = self.draft()
            price = doc["case"]["price"]
            self.assertEqual(price["remaining_card_ns"], 128_000_000_007)
            self.assertEqual(price["reprofile_s"], 25)
            self.assertEqual(
                price["draft_tps"], min(r["draft_tps"] for r in self.prices["new_optimized"])
            )
            self.assertEqual(doc["review"]["case_sha256"], digest(doc["case"]))
            self.assertEqual(doc["review"]["old_best"]["batches"], self.prices["old_best"])
            self.assertFalse(doc["device_requested"] or doc["deployment_permitted"])
            self.assertEqual(digest(self.case), original)
            c = self.results[2]["contract"]
            c["slots"][0][0]["input_ids_sha256"] = digest("different")
            with self.assertRaisesRegex(ValueError, "unpaired"):
                self.draft()
            self.selection["cohort_sha256"] = digest("wrong")
            with self.assertRaisesRegex(ValueError, "lineage"):
                self.draft()

    def test_incumbent_and_selection_are_checked_before_rates(self):
        altered = deepcopy(self.selection)
        altered["remaining_card_ns"] += 1
        with self.assertRaisesRegex(ValueError, "different calibration selection"):
            cal.draft(
                self.results,
                selection=altered,
                selection_sha256=digest(self.selection),
                **self.opts,
            )
        self.opts["old_original"].write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "incumbent"):
            self.draft()
        with self.assertRaisesRegex(ValueError, "fresh remaining"):
            cal._screen_price([self.prices["new_native"]], 0, 1)
