"""Threshold comparisons on reviewed fixture ledgers. No measured model performance."""

from fractions import Fraction
import json
import math
import unittest

import switch_holdout_cases as fixtures
from switch_holdout_cases import digest, jc, memory, transfer


class TransferThreshold(unittest.TestCase):
    def setUp(self):
        self.data = fixtures.JointHoldout()
        self.addCleanup(self.data.doCleanups)
        self.data.setUp()

    def add(self, day, model, tps, *, mixed=False):
        return self.data.add(day, model, ms=16000 / tps, implementation="active", mixed=mixed)

    def test_paid_tie_costs_and_veto_are_identical_live_and_in_holdout(self):
        a = self.add(1, "A", 200)
        b = self.add(2, "B", 130)
        c = self.add(3, "C", 100)
        ledger = self.data.account(a, b, c)
        report = self.data.report(cost=0.3, accounting=ledger, budget_card_ns=40 * 10**9)
        trial = report["trials"][1]
        # The signed gain and the numerical prediction error are not rewritten.
        self.assertEqual(trial["gain"], 130 / 100 - 1)
        self.assertGreater(trial["gain"], 0.3)
        self.assertEqual(trial["errors"]["zero"], trial["gain"])
        self.assertTrue(trial["unsafe_or_unprofitable"])
        self.assertEqual(report["trials"][2]["blocked_by"], [b])
        prefix = report["budget"]
        self.assertEqual(prefix["first_excluded"], c)
        self.assertEqual(prefix["spent_card_ns"], 40 * 10**9)
        for group in (prefix, prefix["slices"]["by"]["model"]["B"]):
            for key in ("nearest", "calibrated"):
                totals = group["strategies"][key]
                self.assertEqual(totals["attempts"], 1)
                self.assertEqual(totals["negative_transfer_rate"], 1)
                self.assertEqual(totals["negative_transfer_card_ns"], 20 * 10**9)
                self.assertEqual(totals["no_net_gain_card_ns"], 20 * 10**9)
                self.assertEqual(totals["nonpositive_gain_card_ns"], 0)
                self.assertEqual(totals["rejected_above_threshold_card_ns"], 0)
        f = self.data.f
        case = self.data.cases[c]
        policy = dict(
            f.policy,
            cost=0.3,
            case_sha256=digest(case),
            references=[digest(["C", case["workloads"][0]])],
            implementation_sha256=digest("active"),
            transition_sha256=digest(["review", c]),
        )

        def live(cost):
            return transfer.priors(
                f.root, case, dict(policy, cost=cost), f.profile, [f.cfg], before="2026-11-03"
            )

        self.assertEqual(live(0.3), {})
        self.assertIn(digest(f.cfg), live(math.nextafter(0.3, 0.0)))
        self.assertEqual(ledger, self.data.account(a, b, c))
        self.assertNotIn("comparison_rates", json.dumps(report, allow_nan=False))

    def test_same_target_and_probe_veto_change_only_at_the_decimal_boundary(self):
        b = self.add(1, "B", 130)
        root = self.data.f.root
        entry = memory.inventory(root)[0]
        target = entry["samples"][0]["target"]
        for cost, veto in (
            (math.nextafter(0.3, 0.0), False),
            (0.3, True),
            (math.nextafter(0.3, math.inf), True),
        ):
            with self.subTest(cost=cost):
                for probes in ((), (b,)):
                    verdict = memory.recommend(target, root=root, cost=cost, probes=probes)
                    self.assertEqual(verdict["route"] == "avoid", veto)
                    self.assertEqual(verdict["evidence"][0]["gain"], 130 / 100 - 1)
                    self.assertNotIn("comparison_rates", verdict["evidence"][0])
                batch = memory.recommend_many([target], root=root, costs=[cost])
                self.assertEqual(batch[0]["route"] == "avoid", veto)
        json.dumps(entry, allow_nan=False)

    def test_mixed_uses_ratio_of_arm_medians_and_preserves_charge(self):
        a = self.add(1, "A", 200, mixed=True)
        b = self.add(2, "B", 130, mixed=True)
        result = self.data.report(
            cases=list(self.data.cases.values()),
            cost=0.3,
            accounting=self.data.account(a, b),
            budget_card_ns=40 * 10**9,
        )
        self.assertTrue(result["trials"][1]["unsafe_or_unprofitable"])
        stats = result["budget"]["strategies"]["calibrated"]
        self.assertEqual(stats["no_net_gain_card_ns"], 20 * 10**9)
        self.assertEqual(stats["negative_transfer_cost_share"], 1)

    def test_only_a_verified_joint_pair_gets_a_comparison_basis(self):
        self.add(1, "A", 200)
        self.data.add(2, "B", bad=True)
        self.data.add(3, "C", pending=True)
        rows = memory.inventory(self.data.f.root)
        self.assertEqual([r["id"] for r in rows if "comparison_rates" in r], [rows[0]["id"]])
        target = dict(rows[0]["samples"][0]["target"], workload="service")
        for protocol in (None, "legacy", []):
            with self.subTest(protocol=protocol):
                record = dict(
                    schema="model-tuning-experiment/v1",
                    status="completed",
                    decision="accepted",
                    artifacts=["sha256:" + digest("old")],
                    protocol=protocol,
                    comparison_rates=[(1, [1], [1])],
                )
                legacy = memory.attach(
                    record, target, gain=0.5, matched=True, evidence=digest("old")
                )
                sample = memory._samples(legacy)[0]
                self.assertNotIn("comparison_rates", sample)
                self.assertFalse(memory._unsafe(dict(category="paired"), sample, 0.3))


def cell(weight, control, treatment):
    return dict(
        workload=dict(weight=weight),
        control=dict(throughput_tps=control),
        treatment=dict(throughput_tps=treatment),
    )


class GainBasis(unittest.TestCase):
    def flags(self, results, cost):
        row = dict(category="paired", comparison_rates=jc.gain_basis(results))
        return memory.gain_flags(row, dict(gain=0.3, matched=True), cost)

    def test_neighboring_measurements_have_no_tolerance_band(self):
        for rate, veto in (
            (math.nextafter(130.0, 0.0), True),
            (130, True),
            (math.nextafter(130.0, math.inf), False),
        ):
            with self.subTest(rate=rate):
                flags = self.flags(dict(cells=[cell(1, 100, rate)]), 0.3)
                self.assertEqual(flags["no_net_gain"], veto)

    def test_exact_weighted_ratios_and_zero_cancellation(self):
        data = dict(cells=[cell(0.1, 100, 110), cell(0.2, 200, 280)])
        self.assertEqual(jc.comparison_gain(jc.gain_basis(data)), Fraction(3, 10))
        self.assertTrue(self.flags(data, 0.3)["no_net_gain"])
        self.assertFalse(self.flags(data, math.nextafter(0.3, 0.0))["no_net_gain"])
        zero = dict(cells=[cell(1, 100, 110), cell(1, 100, 90)])
        self.assertGreater((110 / 100 - 1) + (90 / 100 - 1), 0)
        flags = self.flags(zero, 0.0)
        self.assertTrue(flags["nonpositive_gain"])
        self.assertTrue(flags["no_net_gain"])

    def test_even_wall_median_precedes_division_and_overrides_class_gains(self):
        data = dict(
            cells=[cell(1, 100, 200)],
            wall=dict(
                control=[dict(throughput_tps=v) for v in (1, 99, 101, 1000)],
                treatment=[dict(throughput_tps=v) for v in (131, 129, 10, 160)],
            ),
        )
        self.assertEqual(jc.comparison_gain(jc.gain_basis(data)), Fraction(3, 10))
        self.assertTrue(self.flags(data, 0.3)["no_net_gain"])


if __name__ == "__main__":
    unittest.main()
