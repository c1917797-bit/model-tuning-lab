"""Source settlement to new-model calibration. Pure contract tests with CPU fixtures."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import switch_ascend_incumbent_dp_cases as fx

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_ascend_handoff as handoff

digest = fx.digest


class Transition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Pair(fx.Handoff):
            _class_cleanups = []

        cls.addClassCleanup(Pair.doClassCleanups)
        Pair.setUpClass()
        cls.pair = Pair()
        cls.pair.setUp()
        cls.addClassCleanup(cls.pair.doCleanups)

    def setUp(self):
        p = self.pair
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "pair.json"
        plan = p.reviewed["plan"]
        self.limit = 1500
        self.cost = dict(
            action="review_comparison",
            calibration_card_ns=300,
            remaining_after_calibration_ns=1200,
            job_sha256=digest("source job"),
        )
        self.doc = dict(
            grant=dict(
                hardware_sha256=p.f.hardware,
                allocation_sha256=digest("control"),
                review_sha256=self.cost["job_sha256"],
                limit_ns=1100,
                resources=[1, 3, 2, 4],
            ),
            accounting=dict(
                ledger=dict(leases=[dict(start_ns=100, end_ns=200), dict(start_ns=210, end_ns=360)])
            ),
            settlement=dict(clock_sha256=digest("clock"), settled_card_ns=1000),
        )
        self.control = dict(
            bundle=p.reviewed,
            expected_bundle_sha256=digest(p.reviewed),
            limit_card_ns=self.limit,
            results={
                n: self.sample(i, 10 + i * 40, 45 + i * 45)
                for i, n in enumerate(("new_native", "new_optimized"))
            },
            result_pins={},
        )
        self.plan = plan
        self.args = dict(
            **p.f.pair.roots,
            draft=p.f.draft,
            paths={},
            control_state=self.control,
            old_original=self.path,
        )
        self.save()
        # Isolate the independent approval/accounting authorities. These
        # substitutes do not run in the handoff or the collector.
        self.enter(patch.object(handoff.resume, "assess", return_value=self.cost))
        self.enter(fx._comparison(fx.inc.TREATMENT))

    def enter(self, mock):
        self.addCleanup(mock.stop)
        return mock.start()

    def save(self):
        raw = json.dumps(dict(plan=self.plan, evidence=self.doc)).encode()
        self.path.write_bytes(raw)
        self.args["old_best_evidence_sha256"] = sha256(raw).hexdigest()

    def sample(self, index, begin, end):
        pin = digest(["allocation", index])
        return dict(
            grant=dict(self.doc["grant"], allocation_sha256=pin),
            approval_sha256=digest(["approval", index]),
            settlement=dict(allocation_sha256=pin, settled_card_ns=(end - begin) * 4),
            lease=dict(
                start_ns=begin,
                end_ns=end,
                lease_sha256=digest(["lease", index]),
                clock_sha256=digest("clock"),
            ),
        )

    def test_service_plan_precedes_calibration_and_uses_actual_incumbent(self):
        src = handoff.service_plan.sources
        version = self.control["bundle"]["image"]["versions"]["vllm_ascend"]
        pins = dict(
            schema="switch-completion-source/v1", version=version, sources=src.SOURCES[version]
        )
        options = dict(rootfs="fixture", session_s=60, cleanup_s=8, timeout_s=2)
        # This incumbent fixture has an index only. The planner tests cover
        # actual local checkpoint files and stale manifests separately.
        with (
            patch.object(src, "inventory", return_value=pins),
            patch.object(handoff.service_plan, "_model", return_value=(131072, [1])),
        ):
            with patch.object(handoff.calibration, "_contract") as contract:
                with self.assertRaisesRegex(ValueError, "DP1"):
                    handoff.prepare(**self.args, concurrent=options)
                contract.assert_not_called()
            packet = handoff.prepare(**self.args, concurrent=dict(options, supervisor="external"))
        handoff._check_roles(packet)
        settings = packet["case"]["concurrent_validation"]
        self.assertEqual(settings["supervisor"], "external")
        self.assertGreater(packet["contracts"][-1]["config"]["dp"], 1)
        settings["supervisor"] = "builtin"
        with self.assertRaisesRegex(ValueError, "DP1"):
            handoff._check_roles(packet)
        del settings["supervisor"]
        with self.assertRaisesRegex(ValueError, "generation policy"):
            handoff._check_roles(packet)
        legacy = dict(packet)
        del legacy["service_planner_sha256"]
        handoff._service(legacy, packet["contracts"])
        settings["supervisor"] = "external"
        self.assertNotIn("concurrent_validation", self.args["draft"]["case"])
        self.assertEqual(settings["stop_ids"]["old"], packet["contracts"][-1]["stop_ids"])
        self.assertEqual(settings["stop_ids"]["new"], packet["contracts"][0]["stop_ids"])
        self.assertEqual(settings["source"], pins)
        self.assertEqual(packet["cohort"]["case"]["concurrent_validation"], settings)
        packet["contracts"][-1]["stop_ids"] = [0]
        with self.assertRaisesRegex(ValueError, "generation policy"):
            handoff._check_roles(packet)

    def test_selected_configuration_is_the_one_the_independent_launcher_will_rebuild(self):
        packet = handoff.prepare(**self.args)
        self.assertEqual(packet["remaining_card_ns"], 200)
        self.assertFalse(packet["device_requested"])
        self.assertEqual(packet["action"], "review_calibrations")
        self.assertTrue(packet["old"]["coordinated_dp"])
        self.assertNotIn("coordinated_dp", packet["case"])
        self.assertEqual(
            [x["name"] for x in packet["contracts"]], ["new_native", "new_optimized", "old_best"]
        )
        for c in packet["contracts"]:
            side, kwargs = handoff.launch_args(packet, c, self.path)
            rebuilt = fx.cal.prepare(
                self.args[side],
                packet["cohort"],
                image=packet["image"],
                hardware_sha256=packet["hardware_sha256"],
                **kwargs,
            )
            self.assertEqual(digest(c), digest(rebuilt))
        self.assertEqual(packet["contracts"][-1]["config"], packet["old"]["baseline"])
        self.assertTrue(packet["contracts"][-1]["coordinated_dp"])
        self.assertTrue(all(not c["coordinated_dp"] for c in packet["contracts"][:-1]))
        self.pair.f.pair.engine.assert_not_called()

    def test_reject_foreign_job_overlapping_clocks_and_missing_or_wrong_original(self):
        for fault in ("wrong_job", "overlap", "overgrant", "changed_original", "wrong_allocation"):
            with self.subTest(fault=fault):
                original = deepcopy(self.doc)
                if fault == "wrong_job":
                    self.doc["grant"]["review_sha256"] = digest("different")
                elif fault == "overlap":
                    self.doc["accounting"]["ledger"]["leases"][0]["start_ns"] = 64
                elif fault == "overgrant":
                    self.doc["grant"]["limit_ns"] = 1201
                elif fault == "wrong_allocation":
                    self.doc["grant"]["allocation_sha256"] = digest(["allocation", 1])
                self.save()
                if fault == "changed_original":
                    self.path.write_bytes(self.path.read_bytes() + b" ")
                with self.assertRaises(ValueError):
                    handoff.prepare(**self.args)
                self.doc = original

    def test_grants_do_not_reclaim_spent_cost_or_replay_prior_sample(self):
        packet = handoff.prepare(**self.args)
        pins = list(map(digest, packet["contracts"]))

        def assess(results):
            return handoff.assess(
                packet,
                expected_sha256=digest(packet),
                results=results,
                result_pins=[digest(r) for r in results],
            )

        self.assertEqual(assess([])["next_contract_sha256"], pins[0])
        one = self.sample(5, 400, 410)
        one["contract"] = packet["contracts"][0]
        with self.assertRaises((ValueError, KeyError)):
            assess([one])
        self.enter(patch.object(fx.cal, "rates", return_value=[]))
        ready = assess([one])
        self.assertEqual(ready["remaining_card_ns"], 160)
        self.assertEqual(ready["next_contract_sha256"], pins[1])
        for bad in (
            dict(one, contract=packet["contracts"][1]),
            dict(one, lease=dict(one["lease"], start_ns=300)),
            dict(one, grant=self.doc["grant"]),
            dict(one, grant=self.sample(0, 400, 410)["grant"]),
        ):
            with self.assertRaises(ValueError):
                assess([bad])
        one["settlement"]["settled_card_ns"] = 200
        one["lease"]["end_ns"] = 450
        stop = assess([one])
        self.assertEqual(stop["action"], "stop_budget")
        self.assertNotIn("next_contract_sha256", stop)

    def test_probe_charges_cannot_be_spent_again_on_the_candidate(self):
        pin = digest("approved treatment")
        packet = handoff.prepare(**self.args, patch_sha256=pin)
        controls = packet["contracts"]
        self.assertEqual([c["patch_sha256"] for c in controls], [None, pin, None])
        one = dict(self.sample(5, 400, 410), contract=controls[0])
        args = dict(
            packet=packet, expected_sha256=digest(packet), results=[one], result_pins=[digest(one)]
        )
        self.enter(patch.object(fx.cal, "rates", return_value=[]))
        request, remaining = handoff.patch_request(**args)
        self.assertEqual(remaining, 160)
        self.assertEqual(request["patch_sha256"], pin)
        self.assertEqual(request["config"], controls[1]["config"])
        grant = dict(
            self.doc["grant"],
            schema="switch-ascend-grant/v1",
            scope="ascend",
            allocation_sha256=digest("fresh"),
            review_sha256=digest(controls[1]),
            expires_unix_ns=10**18,
            limit_ns=160,
        )
        receipt = dict(
            grant=dict(allocation_sha256=digest("probe")),
            closed=[dict(lease=dict(start_ns=410))],
            settlement=dict(settled_card_ns=20),
        )
        self.enter(patch.object(handoff, "_clock", return_value=digest("clock")))
        launch = self.enter(patch.object(fx.cal, "run"))
        with self.assertRaisesRegex(ValueError, "funding"):
            handoff.run_probe(
                self.args["target"],
                **args,
                shared=None,
                grant=grant,
                grant_sha256=digest(grant),
                approve=self.fail,
                archive=None,
                patch=self.fail,
            )

        def attempt(proof):
            handoff.run_next(
                self.args["source"],
                self.args["target"],
                self.root,
                **args,
                old_original=self.path,
                shared=None,
                grant=grant,
                grant_sha256=digest(grant),
                approve=None,
                archive=None,
                patch=self.fail,
                patch_state=(proof, digest(proof)) if proof else None,
            )

        with self.assertRaisesRegex(ValueError, "missing patch"):
            attempt(None)
        grant["limit_ns"] = 141
        with self.assertRaisesRegex(ValueError, "remaining budget"):
            attempt(receipt)
        grant["limit_ns"] = 140
        with self.assertRaisesRegex(ValueError, "overlapping"):
            attempt(dict(receipt, closed=[dict(lease=dict(start_ns=409))]))
        launch.assert_not_called()
        attempt(receipt)
        launch.assert_called_once()
        self.assertEqual(launch.call_args.kwargs["patch_state"][1], digest(receipt))
        self.assertEqual(launch.call_args.kwargs["patch_sha256"], pin)

    def test_exact_grant_rebuild_and_repricing_cannot_restore_spent_credit(self):
        packet = handoff.prepare(**self.args)
        pins = list(map(digest, packet["contracts"]))
        args = dict(
            packet=packet,
            expected_sha256=digest(packet),
            results=[],
            result_pins=[],
            old_original=self.path,
        )
        grant = dict(
            self.doc["grant"],
            schema="switch-ascend-grant/v1",
            scope="ascend",
            review_sha256=pins[0],
            allocation_sha256=digest("calibration"),
            expires_unix_ns=10**18,
            limit_ns=200,
        )
        launch = self.enter(patch.object(fx.cal, "run"))

        def run(g):
            handoff.run_next(
                self.args["source"],
                self.args["target"],
                self.root,
                **args,
                shared=None,
                grant=g,
                grant_sha256=digest(g),
                approve=None,
                archive=None,
            )

        for override in (
            dict(limit_ns=201),
            dict(allocation_sha256=digest("control")),
            dict(resources=[1, 2, 3, 4]),
            dict(review_sha256=pins[1]),
        ):
            with self.assertRaises(ValueError):
                run(dict(grant, **override))
        launch.assert_not_called()
        with patch.object(handoff, "_clock", return_value=digest("clock")) as clock:
            run(grant)
            clock.assert_called_once_with("ascend")
            launch.assert_called_once()
            self.assertEqual(launch.call_args.args[2], self.root / pins[0])
        self.enter(patch.object(fx.cal, "rates", return_value=[]))
        for i, c in enumerate(packet["contracts"]):
            result = self.sample(4 + i, 400 + i * 15, 410 + i * 15)
            result["contract"] = c
            args["results"].append(result)
            args["result_pins"].append(digest(result))
        end = handoff.assess(**{k: v for k, v in args.items() if k != "old_original"})
        self.assertEqual(end["remaining_card_ns"], 80)
        self.assertNotIn("next_contract_sha256", end)
        selection = dict(end["subject"], reviewer_sha256=digest("review"), reprofile_s=2)

        def finish(**updates):
            choice = dict(selection, **updates)
            return handoff.draft(
                **args, selection=choice, selection_sha256=digest(choice), catalog={}
            )

        with patch.object(fx.cal, "draft") as draft:
            for updates in (
                dict(remaining_card_ns=81),
                dict(captures=selection["captures"][:-1]),
                dict(cohort_sha256=digest("other")),
            ):
                with self.assertRaises(ValueError):
                    finish(**updates)
            draft.assert_not_called()
            finish(remaining_card_ns=79)
            draft.assert_called_once()
            self.assertEqual(draft.call_args.kwargs["old"], packet["old"])
