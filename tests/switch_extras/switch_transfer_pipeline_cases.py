"""Pipeline layout counterexamples on disposable test ledgers only."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import switch_holdout_cases as fixture
from switch_holdout_cases import digest, jc, transfer

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_joint_holdout as replay
    import switch_space as space


LINEAR = "linear_attention"
FULL = "full_attention"
EVEN = [LINEAR, LINEAR, LINEAR, FULL] * 16
CLUSTER = [FULL] * 16 + [LINEAR] * 48


class PipelineTransfer(unittest.TestCase):
    def setUp(self):
        self.data = fixture.JointHoldout()
        self.data.setUp()
        self.addCleanup(self.data.doCleanups)
        self.f = self.data.f
        self.f.cfg = dict(self.f.case["baseline"], tp=2, pp=2)

    def case(self, name, layout):
        case = deepcopy(self.f.case)
        case["workloads"] = case["workloads"][:1]
        case["model"].update(
            name=name, config_sha256=digest([name, layout]), weight_index_sha256=digest(name)
        )
        if layout is not None:
            case["model"]["layer_types"] = layout.copy()
        return case

    def protocol(self, case, cfg=None):
        return jc.contract(case, self.f.policy, self.f.profile, cfg or self.f.cfg)

    def pair(self, old, new, *, mixed=False):
        a = self.data.add(1, "Source", prepared=self.case("Source", old), mixed=mixed)
        b = self.data.add(4, "Target", prepared=self.case("Target", new), mixed=mixed)
        case = self.data.cases[b]
        policy = dict(
            self.f.policy,
            case_sha256=digest(case),
            references=[digest(["Target", case["workloads"][0]])],
        )
        live = transfer.priors(
            self.f.root, case, policy, self.f.profile, [self.f.cfg], before="2026-11-04"
        )
        report = self.data.report(cost=policy["cost"], cases=list(self.data.cases.values()))
        return a, live, report["trials"][-1]

    def test_equal_totals_different_stage_pressure_no_positive_prior(self):
        balanced, clustered = self.case("Source", EVEN), self.case("Target", CLUSTER)
        a, b = [space.estimate(case, self.f.cfg) for case in (balanced, clustered)]
        self.assertTrue(a["feasible"] and b["feasible"])
        self.assertGreater(b["kv_required_gib"], 1.7 * a["kv_required_gib"])
        _, live, held = self.pair(EVEN, CLUSTER)
        self.assertEqual(list(live), [])
        self.assertEqual(held["abstention"], "pipeline_mismatch")
        self.assertEqual(held["train_ids"], [])

    def test_same_stage_counts_but_reordered_layers_are_not_equivalent(self):
        _, live, held = self.pair(EVEN, EVEN[::-1], mixed=True)
        self.assertEqual(list(live), [])
        self.assertEqual(held["abstention"], "pipeline_mismatch")

    def test_known_layout_roundtrips_and_matches_live_prediction(self):
        key, live, held = self.pair(EVEN, EVEN)
        hint = live[digest(self.f.cfg)]
        self.assertEqual(hint["ids"], [key])
        self.assertEqual(held["train_ids"], [key])
        self.assertEqual(held["net_lower"], hint["net_lower"])
        self.assertGreater(hint["net_lower"], 0)

    def test_legacy_record_can_replay_but_cannot_supply_a_pipeline_prior(self):
        _, live, held = self.pair(None, EVEN)
        self.assertEqual(list(live), [])
        self.assertEqual(held["abstention"], "pipeline_unknown")
        unknown = self.case("Target", None)
        known = self.protocol(self.case("Source", EVEN))
        self.assertEqual(jc.pipeline_compatibility(unknown, self.f.cfg, known), "pipeline_unknown")

    def test_missing_target_order_abstains_in_both_paths(self):
        _, live, held = self.pair(EVEN, None)
        self.assertEqual(list(live), [])
        self.assertEqual(held["abstention"], "pipeline_unknown")

    def test_raw_arrivals_cannot_retroactively_attest_legacy_layer_order(self):
        key = self.data.add(1, "Old", prepared=self.case("Old", EVEN), mixed=True)
        case = self.data.cases[key]
        protocol = transfer._history(self.f.root, None)[0]["record"]["protocol"]
        protocol.pop("pipeline")
        # Reconstruct the prior schema using the original (still pinned) raw case.
        original = deepcopy(case)
        env = jc.target_for(case["model"], protocol)
        old, _, _ = replay._query(protocol, env, {digest(case): case}, 0.1, 0)
        self.assertEqual(case, original)
        self.assertNotIn("layer_types", old["model"])
        self.assertEqual(
            jc.pipeline_compatibility(old, self.f.cfg, self.protocol(case)), "pipeline_unknown"
        )

    def test_new_layout_does_not_remove_an_applicable_legacy_quality_veto(self):
        rejection = self.data.add(
            2, "Unspecified", prepared=self.case("Unspecified", None), bad=True
        )
        _, live, held = self.pair(EVEN, EVEN)
        self.assertEqual(list(live), [])
        self.assertEqual(held["abstention"], "negative_veto")
        self.assertIn(rejection, held["blocked_by"])

    def test_both_arms_bound_even_when_only_control_uses_pp(self):
        case = self.case("Source", EVEN)
        one = case["baseline"]
        case["baseline"] = self.f.cfg
        protocol = self.protocol(case, one)
        pipeline = protocol["pipeline"]
        self.assertEqual(pipeline["layer_types"], EVEN)
        self.assertEqual(pipeline["control"], [dict(full_layers=8, linear_layers=24)] * 2)
        self.assertEqual(pipeline["treatment"], [dict(full_layers=16, linear_layers=48)])
        self.assertEqual(jc.pipeline_compatibility(case, one, protocol), "compatible")
        env = jc.target_for(case["model"], protocol)
        summary = dict(env, name=env["model"])
        self.assertEqual(jc.target_for(summary, protocol), env)
        other = deepcopy(case)
        other["model"]["layer_types"].reverse()
        self.assertNotEqual(
            jc.memory_target(other, self.f.policy, self.f.profile, one)["workload"], env["workload"]
        )
        with self.assertRaises(ValueError):
            jc.target_for(other["model"], protocol)
        for field in ("control", "treatment"):
            for value in (True, 8.0, -1):
                bad = deepcopy(protocol)
                bad["pipeline"][field][0]["full_layers"] = value
                with self.assertRaises(ValueError):
                    jc.target_for(summary, bad)
        bad = deepcopy(protocol)
        bad["pipeline"]["layer_types"] = CLUSTER
        with self.assertRaises(ValueError):
            jc.target_for(summary, bad)
        bad = deepcopy(protocol)
        bad["control"]["pp"] = 4
        with self.assertRaises(ValueError):
            jc.target_for(summary, bad)
        bad = dict(summary, structure=dict(summary["structure"], full_layers=16.0))
        with self.assertRaises(ValueError):
            jc.target_for(bad, protocol)

    def test_bad_layout_and_unequal_partition_rejected(self):
        for layout in ([], EVEN[:-1], [FULL] * 64, ["unknown", *EVEN[1:]]):
            with self.assertRaises(ValueError):
                self.protocol(self.case("Source", layout))
        for pp in (3, 0, False, 2.0):
            with self.assertRaises(ValueError):
                self.protocol(self.case("Source", EVEN), dict(self.f.cfg, pp=pp))

    def test_single_stage_and_nonhybrid_keep_original_contract(self):
        case = self.case("Target", EVEN)
        cfg = dict(case["baseline"], tp=2, dp=2)
        legacy = self.protocol(case, cfg)
        self.assertNotIn("pipeline", legacy)
        self.assertEqual(jc.pipeline_compatibility(case, cfg, legacy), "compatible")
        case["model"].pop("layer_types")
        self.assertEqual(self.protocol(case, cfg), legacy)
        case["model"]["structure"].update(linear_layers=0, full_layers=64)
        case["model"]["layer_types"] = [FULL] * 64
        full = self.protocol(case)
        self.assertNotIn("pipeline", full)
        self.assertEqual(jc.pipeline_compatibility(case, self.f.cfg, full), "compatible")
