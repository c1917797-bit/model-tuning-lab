"""Disposable paired observations. These are calibration checks, not service data."""

from copy import deepcopy
from itertools import product
import json
from statistics import median, pstdev
import unittest

import yaml

import switch_transfer_guard_cases as guards
from switch_holdout_cases import digest, memory, transfer


class ObservationNoise(unittest.TestCase):
    def setUp(self):
        self.guard = guards.TransferGuards()
        self.guard.setUp()
        self.addCleanup(self.guard.doCleanups)
        self.data = self.guard.data
        self.f = self.guard.f

    def fit(self, target, **kw):
        return self.guard.live(self.data.cases[target], **kw).get(digest(self.f.cfg))

    def test_equivalent_weight_units_cannot_drop_a_failure(self):
        self.data.add(1, "A")
        failed = self.data.add(2, "B", bad=True)
        case = deepcopy(self.data.cases[failed])
        case["model"].update(name="Target", weight_index_sha256=digest("Target"))
        case["workloads"][0]["weight"] *= 4
        target = self.data.add(4, "Target", prepared=case)
        trial = self.data.report()["trials"][-1]
        self.assertIn(failed, trial["blocked_by"])
        self.assertEqual(trial["abstention"], "negative_veto")
        self.assertIsNone(self.fit(target))

    def test_scale_only_exception_is_narrow(self):
        f = self.f
        f.insert()
        original = f.hints()[digest(f.cfg)]
        for w in f.case["workloads"]:
            w["weight"] *= 10
        scaled = f.hints()[digest(f.cfg)]
        self.assertEqual(original["posterior"], scaled["posterior"])
        self.assertEqual(original["sd"], scaled["sd"])
        f.case["workloads"][0]["weight"] += 1
        self.assertEqual(f.hints(), {})
        f.case["workloads"][0]["weight"] -= 1
        f.case["workloads"][0]["input_tokens"] -= 1
        self.assertEqual(f.hints(), {})
        f.case["workloads"][0]["input_tokens"] += 1
        f.case["baseline_goals"] = [
            dict(workload_sha256=digest(w), max_ttft_ms=1, max_tpot_ms=1, min_throughput_tps=1)
            for w in f.case["workloads"]
        ]
        self.assertEqual(f.hints(), {})

    def test_scale_only_change_cannot_hide_a_target_side_veto(self):
        source = self.data.add(1, "A")
        failed = self.data.add(2, "Target", bad=True)
        case = deepcopy(self.data.cases[failed])
        refs = [digest(["Target", w]) for w in case["workloads"]]
        for w in case["workloads"]:
            w["weight"] *= 10
        f = self.f
        policy = dict(f.policy, case_sha256=digest(case), references=refs)

        def hints(day):
            return transfer.priors(f.root, case, policy, f.profile, [f.cfg], before=day)

        self.assertEqual(hints("2026-11-02")[digest(f.cfg)]["ids"], [source])
        self.assertEqual(hints("2026-11-03"), {})

    def test_repeated_source_preserves_evidence_without_counting_a_new_model(self):
        a = self.data.add(1, "A")
        b = self.data.add(2, "A")
        target = self.data.add(4, "Target")
        solo = self.fit(target, before="2026-11-02")
        paired = self.fit(target)
        self.assertEqual(paired["ids"], [a, b])
        self.assertEqual(len(set(paired["canonical_evidence"])), 2)
        self.assertEqual(solo["sd"], paired["sd"])
        self.assertEqual(solo["posterior"], paired["posterior"])
        self.assertIsNone(self.fit(target, cost=0.26))
        trial = self.data.report(cost=0.26)["trials"][-1]
        self.assertEqual(trial["abstention"], "uncertain_gain")
        self.assertEqual(trial["source_groups"][0]["ids"], [a, b])
        self.assertIsNone(trial["source_groups"][0]["paired_sd"])

    def test_real_dispersion_of_retests_and_veto_are_not_averaged_away(self):
        self.data.add(1, "A")
        self.data.add(2, "A", ms=150)
        target = self.data.add(4, "Target")
        self.assertIsNone(self.fit(target))
        trial = self.data.report()["trials"][-1]
        self.assertGreater(trial["source_groups"][0]["between_sd"], 0.3)
        failed = self.data.add(3, "A", bad=True)
        veto = self.data.report()["trials"][-1]
        self.assertEqual(veto["blocked_by"], [failed])
        self.assertEqual(veto["abstention"], "negative_veto")
        self.assertIsNone(self.fit(target))

    def test_independent_states_are_separate_and_other_hardware_is_ignored(self):
        a = self.data.add(1, "A")
        b = self.data.add(2, "B")
        self.data.add(3, "C", bad=True, soc="other")
        target = self.data.add(4, "Target")
        fit = self.fit(target, cost=0.26)
        self.assertEqual(fit["ids"], [a, b])
        self.assertGreater(fit["net_lower"], 0)
        self.assertEqual(len(self.data.report()["trials"][-1]["source_groups"]), 2)
        case = deepcopy(self.data.cases[target])
        case["hardware"]["hbm_gib"] *= 2
        self.assertEqual(self.guard.live(case), {})
        self.f.cfg["operator_sha256"] = digest("other operator")
        self.assertIsNone(self.fit(target))

    def vary_pairs(self, key, *, first_ms=1500):
        # Preserve arm medians and cells while changing the verified paired spread.
        path = self.f.dest / (key + ".yaml")
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        results = doc["results"]
        for arm, durations in (("control", [1600, 160, 16]), ("treatment", [first_ms, 100, 80])):
            for j, ms in enumerate(durations):
                results["wall"][arm][j].update(wall_ms=ms, throughput_tps=16000 / ms)
                results["cells"][0]["trace"][arm][j].update(end_ms=ms, throughput_tps=16000 / ms)
        path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        ledger = json.loads(self.f.ledger.read_text())
        ledger[key]["sha256"] = memory.lessons.digest(path)
        self.f.ledger.write_text(json.dumps(ledger))

    def test_same_medians_opposite_paired_reliability(self):
        source = self.data.add(1, "A", mixed=True)
        target = self.data.add(4, "Target", mixed=True)
        self.assertGreater(self.fit(target)["net_lower"], 0)
        self.vary_pairs(source)
        self.assertIsNone(self.fit(target))
        trial = self.data.report(cases=[self.data.cases[target]])["trials"][-1]
        self.assertAlmostEqual(trial["raw_nearest"], 0.6)
        self.assertEqual(trial["abstention"], "uncertain_gain")
        self.assertAlmostEqual(trial["source_groups"][0]["paired_sd"], 0.5750277489444218)

    def test_legacy_median_win_and_pooled_loss_cannot_be_a_positive_source(self):
        source = self.data.add(1, "A", mixed=True)
        target = self.data.add(4, "Target", mixed=True)
        self.assertGreater(self.fit(target)["net_lower"], 0)
        self.vary_pairs(source, first_ms=2000)
        self.assertIsNone(self.fit(target))
        trial = self.data.report(cases=[self.data.cases[target]])["trials"][-1]
        self.assertEqual(trial["source_groups"], [])
        self.assertEqual(trial["held_sources"], {source: "source_review"})

    def test_bootstrap_oracle_preserves_pair_order_and_ratio_of_medians(self):
        for a, b in [([10, 100, 1000], [8, 160, 200]), ([90, 100, 110, 120], [100, 130, 101, 150])]:
            draws = [
                median(b[i] for i in pick) / median(a[i] for i in pick) - 1
                for pick in product(range(len(a)), repeat=len(a))
            ]
            self.assertAlmostEqual(transfer._paired_sd(a, b), pstdev(draws))
            self.assertAlmostEqual(transfer._paired_sd(a[::-1], b[::-1]), pstdev(draws))
        self.assertEqual(transfer._paired_sd([10] * 10, [16] * 10), 0)
        self.assertEqual(sum(transfer._patterns(10)[1]), 10**10)

    def test_mixed_heterogeneous_noise_matches_closed_form_update(self):
        self.data.add(1, "A", mixed=True)
        b = self.data.add(2, "B", mixed=True)
        target = self.data.add(4, "Target", mixed=True)
        self.vary_pairs(b)
        fit = self.fit(target)
        # Same design x=(1, 0.15, 0, ...), two unequal observation variances.
        precision = 1 / 0.1**2 + 1 / 0.5750277489444218**2
        q = precision / (1 + (1 + 0.15**2) * precision)
        self.assertAlmostEqual(fit["posterior"], 0.6 * q)
        self.assertAlmostEqual(fit["sd"] ** 2, 1 - q)
        trial = self.data.report(cases=[self.data.cases[target]])["trials"][-1]
        self.assertEqual(trial["predictions"]["calibrated"], fit["posterior"])
        self.assertEqual(trial["source_groups"], fit["features"]["source_groups"])
