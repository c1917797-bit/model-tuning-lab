"""Cold screening clocks through a reversed source study and target DP handoff."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import switch_ascend_handoff_cases as fx
import switch_ascend_onboard_cases as onboard

digest, handoff = fx.digest, fx.handoff
control = handoff.bundle_api.control
capacity = control.prep.capacity


def _traffic(case):
    return [
        dict(
            workload_sha256=digest(w),
            concurrency=w["batch"],
            cache_hit_rate=0,
            arrivals_ms=[10 * i for i in range(w["batch"])],
        )
        for w in case["workloads"]
    ]


class ArrivalHandoff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Pair(fx.Transition):
            _class_cleanups = []

        original = onboard.Onboard.run_pair

        def timed(pair, **changes):
            pair.policy.update(traffic=_traffic(pair.policy), batch_timeout_ms=10)
            return original(pair, **changes)

        cls.addClassCleanup(Pair.doClassCleanups)
        with patch.object(onboard.Onboard, "run_pair", timed):
            Pair.setUpClass()
        cls.f = Pair()
        cls.addClassCleanup(cls.f.doCleanups)
        cls.f.setUp()
        cls.draft = cls.f.args["draft"]
        cls.packet = handoff.prepare(**cls.f.args, target_replicas=True, max_candidates=2)

    def test_reverse_source_study_and_calibration_occupy_only_fixed_groups(self):
        case = self.draft["case"]
        self.assertEqual(case["traffic"], _traffic(case))
        self.assertNotIn("traffic", self.draft["old"])
        bundle = self.f.control["bundle"]
        self.assertEqual(bundle["draft_sha256"], digest(self.draft))
        profiles = self.f.plan["preflight"]["profiles"]
        self.assertEqual(profiles["old"], capacity.fixed_profile(case))
        self.assertEqual(bundle["cohort"]["case"], profiles["new"])
        for role in ("new", "old"):
            self.assertFalse({"traffic", "batch_timeout_ms"}.intersection(profiles[role]))
        for name, contract in bundle["contracts"].items():
            rebuilt = handoff.calibration.prepare(
                self.f.args["source"],
                bundle["cohort"],
                name=name,
                old=profiles["old"],
                config=contract["source_config"],
                coordinated_dp=contract["coordinated_dp"],
                expected_cohort_sha256=bundle["cohort_sha256"],
                **self.f.pair.args,
            )
            self.assertEqual(digest(rebuilt), digest(contract))
        self.f.pair.f.pair.engine.assert_not_called()

    def test_target_clock_survives_native_and_replica_contract_reconstruction(self):
        packet = self.packet
        case = packet["case"]
        self.assertTrue(case["target_replicas"])
        self.assertTrue(packet["old"]["coordinated_dp"])
        self.assertNotIn("traffic", packet["old"])
        self.assertEqual(case["traffic"], self.draft["case"]["traffic"])
        self.assertEqual(case["batch_timeout_ms"], 10)
        self.assertEqual(packet["cohort"]["case"], case)
        self.assertFalse(packet["profile_plan"]["arrival_replayed"])
        self.assertEqual(
            packet["profile_plan"]["traffic_sha256"], digest([case["workloads"], case["traffic"]])
        )
        self.assertEqual([c["config"]["dp"] for c in packet["contracts"]], [1, 2, 1, 2])
        for contract in packet["contracts"]:
            self.assertEqual(list(map(len, contract["slots"])), [1, 5, 8, 16])
            side, kwargs = handoff.launch_args(packet, contract, self.f.path)
            rebuilt = handoff.calibration.prepare(
                self.f.args[side],
                packet["cohort"],
                image=packet["image"],
                hardware_sha256=packet["hardware_sha256"],
                **kwargs,
            )
            self.assertEqual(digest(rebuilt), digest(contract))
        self.f.pair.f.pair.engine.assert_not_called()

    def test_new_clock_requires_new_screen_but_keeps_independent_native_evidence(self):
        case = deepcopy(self.draft["case"])
        case["traffic"][1]["arrivals_ms"][1] += 1
        with self.assertRaisesRegex(ValueError, "screening traffic"):
            control.pick.propose(
                case, self.draft["capacity"]["new"], self.f.pair.f.pair.tokens["new"]
            )
        with self.assertRaisesRegex(ValueError, "source job"):
            handoff.prepare(**dict(self.f.args, draft=dict(self.draft, case=case)))
        # A previous fixed comparison is still evidence about the source alone.
        with fx.fx._comparison(control.NATIVE):
            winner = handoff.incumbent.select(
                self.f.path,
                expected_sha256=self.f.args["old_best_evidence_sha256"],
                case=case,
                old=self.draft["old"],
                **self.f.pair.args,
            )
        self.assertEqual(winner["selected_arm"], control.NATIVE)
        self.assertNotIn("traffic", winner["old"])
        self.assertNotIn("coordinated_dp", winner["old"])

    def test_unverified_or_hot_traffic_is_not_a_source_or_review_input(self):
        case, old = self.draft["case"], self.draft["old"]
        hot, extra = deepcopy(case), deepcopy(case)
        hot["traffic"][-1]["cache_hit_rate"] = 0.1
        extra["traffic"][1]["unknown"] = True
        for target, source in (
            (case, dict(old, traffic=_traffic(old))),
            (case, dict(old, batch_timeout_ms=10)),
            (case, dict(old, baseline=dict(old["baseline"], prefix_cache=1))),
            (dict(case, baseline=dict(case["baseline"], prefix_cache=1)), old),
            (hot, old),
            (extra, old),
        ):
            with self.assertRaises(ValueError):
                control.control_case(target, source)
            with self.assertRaises(ValueError):
                control.review._bindings(
                    target, self.draft["catalog"], source, self.f.pair.f.hardware, digest("old")
                )
            with self.assertRaises(ValueError):
                handoff.incumbent.select(
                    self.f.path,
                    expected_sha256=self.f.args["old_best_evidence_sha256"],
                    case=target,
                    old=source,
                    **self.f.pair.args,
                )

    def test_outer_digest_cannot_join_stale_contracts_to_another_clock(self):
        def assess(packet):
            return handoff.assess(
                packet, expected_sha256=digest(packet), results=[], result_pins=[]
            )

        self.assertEqual(assess(self.packet)["action"], "review_next_calibration")
        for key in ("case", "old", "cohort", "contract"):
            packet = deepcopy(self.packet)
            if key == "case":
                packet[key] = dict(packet[key], batch_timeout_ms=11)
            elif key == "old":
                packet[key]["traffic"] = _traffic(packet[key])
            elif key == "cohort":
                cohort = packet[key]
                cohort["case"] = dict(cohort["case"], batch_timeout_ms=9)
                cohort["case_sha256"] = digest(cohort["case"])
                packet["cohort_sha256"] = digest(cohort)
            else:
                packet["contracts"][-1]["case_sha256"] = digest(
                    capacity.fixed_profile(packet["case"])
                )
                packet["contract_sha256"] = list(map(digest, packet["contracts"]))
            with self.subTest(key=key), self.assertRaises(ValueError):
                assess(packet)
            with self.subTest(key=key), self.assertRaises(ValueError):
                handoff.launch_args(packet, packet["contracts"][0], self.f.path)
