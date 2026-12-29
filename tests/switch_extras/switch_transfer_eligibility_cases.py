"""Audit only date-visible evidence and keep historical costs when fitting abstains."""

import json
import unittest
from unittest.mock import patch

import switch_transfer_history_cost_cases as billing
import switch_transfer_guard_cases as guards
import switch_transfer_pipeline_cases as pipelines
from switch_holdout_cases import digest, transfer


class Eligibility(unittest.TestCase):
    def setUp(self):
        self.fx = billing.HistoryCost()
        self.fx.setUp()
        self.addCleanup(self.fx.doCleanups)
        self.data = self.fx.data
        self.add = self.fx.add

    def test_candidate_veto_and_fitted_sources_are_distinct_but_both_leases_count(self):
        source = self.add(1, "A", source=True)
        failed = self.add(2, "B", source=True, bad=True)
        target = self.add(4, "T")
        bundle = self.data.account(source, failed, target)
        limit = 3 * billing.LEASE
        with patch.object(transfer, "transfer", side_effect=AssertionError("fit after veto")):
            full = self.fx.replay(bundle, limit)
            short = self.fx.replay(bundle, limit - 1)
        (trial,) = full["trials"]
        self.assertEqual(trial["source_audit"], {source: "compatible", failed: "compatible_veto"})
        self.assertEqual(trial["candidate_ids"], [source, failed])
        self.assertEqual(trial["blocked_by"], [failed])
        self.assertEqual(trial["train_ids"], [])
        self.assertEqual(trial["source_groups"], [])
        self.assertEqual(trial["fit_status"], "not_run")
        self.assertEqual(trial["nearest_id"], source)
        self.assertIsNotNone(trial["raw_nearest"])
        self.assertEqual(full["eligibility"]["dependency_pairs"], 2)
        self.assertEqual(full["eligibility"]["fitted_pairs"], 0)
        self.assertEqual(full["eligibility"]["abstentions"], {"negative_veto": 1})
        self.assertEqual(full["budget"]["eligibility"], full["eligibility"])
        self.assertEqual(full["budget"]["spent_card_ns"], limit)
        self.assertEqual(full["budget"]["history_first_used_by"], {source: target, failed: target})
        self.assertEqual(short["eligibility"], full["eligibility"])
        self.assertEqual(short["budget"]["eligibility"]["visible_pairs"], 0)
        self.assertEqual(short["budget"]["spent_card_ns"], 0)
        self.assertEqual(short["budget"]["shortfall_card_ns"], 1)

    def test_exact_history_keeps_comparator_out_of_the_fit(self):
        pin = digest("shared")
        old = self.add(1, "T", transition=pin)
        candidate = self.add(2, "B")
        self.add(3, "T", transition=pin)
        t = self.data.report()["trials"][-1]
        self.assertEqual(t["source_audit"], {old: "exact_history", candidate: "compatible"})
        self.assertEqual(t["candidate_ids"], [candidate])
        self.assertEqual(t["train_ids"], [])
        self.assertEqual(t["fit_status"], "not_run")

    def test_only_visible_sources_enter_the_partition(self):
        good = self.add(1, "A", payload="a")
        same = self.add(2, "Same", payload="t")
        legacy = self.add(3, "Legacy")
        tokenizer = self.add(4, "Tok", payload="b", tokenizer="different")
        hardware = self.add(5, "Soc", payload="c", soc="other")
        other = self.data.add(6, "Runtime", payload="d", implementation="other")
        self.add(7, "Late", payload="e", bad=True, review=10)
        self.add(8, "Peer", payload="f", bad=True, review=9)
        self.add(9, "SameDay", payload="g", bad=True)
        target = self.add(9, "Target", payload="t")
        self.add(10, "Future", payload="z", bad=True)
        report = self.data.report()
        t = next(row for row in report["trials"] if row["id"] == target)
        self.assertEqual(
            t["source_audit"],
            {
                good: "compatible",
                same: "same_checkpoint",
                legacy: "checkpoint_evidence_mismatch",
                tokenizer: "tokenizer_mismatch",
                hardware: "hardware_mismatch",
                other: "implementation_mismatch",
            },
        )
        self.assertEqual(t["train_ids"], [good])
        self.assertEqual(t["fit_status"], "recommended")
        summary = report["eligibility"]
        self.assertEqual(summary["visible_pairs"], sum(summary["dispositions"].values()))
        self.assertEqual(sum(summary["fit_status"].values()), report["targets"])

    def test_fitting_and_numeric_abstention_are_distinct(self):
        source = self.add(1, "A")
        self.add(2, "T")
        for noise, status, trained in (
            (1.0, "insufficient_gain", [source]),
            (1e-300, "unstable_variance", []),
        ):
            with self.subTest(noise=noise):
                t = self.data.report(noise=noise)["trials"][-1]
                self.assertEqual(t["fit_status"], status)
                self.assertEqual(t["train_ids"], trained)
                self.assertEqual(t["candidate_ids"], [source])
                self.assertTrue(t["attempts"]["nearest"])
                self.assertFalse(t["attempts"]["calibrated"])
        with patch.object(transfer, "transfer", side_effect=FloatingPointError):
            failed = self.data.report()["trials"][-1]
            self.assertEqual(failed["fit_status"], "unstable_fit")
            self.assertEqual(failed["train_ids"], [source])

    def test_unavailable_arrival_case_and_incompatible_protocol(self):
        fixed = self.add(1, "A")
        source = self.add(2, "M", mixed=True)
        target = self.add(3, "T", mixed=True)
        missing = self.data.report()["trials"][-1]
        self.assertEqual(
            missing["source_audit"], dict.fromkeys([fixed, source], "missing_executed_traffic_case")
        )
        rows = self.data.report(cases=[self.data.cases[target]])["trials"]
        self.assertEqual(
            rows[-1]["source_audit"], {fixed: "protocol_mismatch", source: "compatible"}
        )

    def test_layout_and_runtime_checks_share_the_decision_gate(self):
        for layout, reason in (
            (None, "pipeline_unknown"),
            (pipelines.CLUSTER, "pipeline_mismatch"),
        ):
            fx = pipelines.PipelineTransfer()
            fx.setUp()
            self.addCleanup(fx.doCleanups)
            key, _, trial = fx.pair(layout, pipelines.EVEN)
            self.assertEqual(trial["source_audit"], {key: reason})
        guard = guards.TransferGuards()
        guard.setUp()
        self.addCleanup(guard.doCleanups)
        bundle = guard.pair()
        a, t = guard.data.report()["trials"]
        self.assertEqual(t["source_audit"], {a["id"]: "runtime_review_required"})
        approved = guard.data.report(runtime_reviews=bundle)["trials"][-1]
        self.assertEqual(approved["source_audit"], {a["id"]: "compatible"})

    def test_paid_details_include_unscored_failures_without_leaking_into_slices(self):
        first = self.add(1, "A")
        bad = self.add(2, "B", bad=True)
        last = self.add(3, "C")
        account = self.data.account(first, bad, last)
        report = self.fx.replay(account, 2 * billing.LEASE)
        budget = report["budget"]
        self.assertEqual(report["eligibility"]["visible_pairs"], 3)
        self.assertEqual(budget["eligibility"]["visible_pairs"], 1)
        self.assertEqual(budget["strategies"]["zero"]["attempted_targets"], {})
        for name in ("nearest", "calibrated"):
            s = budget["strategies"][name]
            self.assertEqual(s["paired_targets"], {})
            self.assertEqual(
                s["attempted_targets"], {bad: dict(card_ns=billing.LEASE, outcome="unmatched")}
            )
            self.assertEqual(s["negative_transfer_card_ns"], billing.LEASE)
            self.assertEqual(s["negative_transfer_rate"], 1)
        self.assertNotIn(bad, json.dumps(budget["slices"]))
        self.assertNotIn(last, json.dumps(budget["strategies"]))
