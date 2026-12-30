"""Offline outcome labels. Durations in these fixtures are never real costs."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import switch_rewrite_quality_cases as q

fx = q.fx
with patch.object(sys, "path", [str(fx.paid.ROOT / "scripts"), *sys.path]):
    import switch_rewrite_outcome as outcome


OLD = "old_best.batch16.regression.requests_per_s"
NEW = "new_native.batch5.regression.ttft_p95_ms"
QUALITY = "independent_quality_rejection"


class Labels(unittest.TestCase):
    def test_control_and_metric_are_distinct(self):
        record = dict(control="old_best", batches=[dict(stable=True)], valid_outputs=True)
        other = "old_best.batch5.regression.tpot_p95_ms"
        result = outcome._classify(record, [other], [OLD])
        self.assertEqual(result["status"], "repeat_failure")
        self.assertEqual(result["matched_reasons"], [])
        self.assertFalse(result["clean_performance"])
        self.assertEqual(outcome._classify(record, [OLD], [NEW])["status"], "unscored")
        self.assertEqual(outcome._classify(record, [], [OLD])["status"], "possible_false_hold")
        self.assertEqual(outcome._classify(record, [], [])["status"], "unscored")
        for bad in (dict(valid_outputs=False), dict(batches=[dict(stable=False)])):
            result = outcome._classify(dict(record, **bad), [], [OLD])
            self.assertEqual(result["status"], "unscored")
            self.assertFalse(result["clean_performance"])

    def test_no_cross_generation_conclusions_from_front_alone(self):
        record = dict(control="new_native", batches=[dict(stable=True)], valid_outputs=True)
        for prior in ([NEW], [OLD], [QUALITY]):
            result = outcome._classify(record, [], prior)
            self.assertEqual(result["status"], "unscored")
            self.assertFalse(result["clean_performance"])
        self.assertEqual(outcome._classify(record, [NEW], [OLD])["status"], "unscored")
        self.assertEqual(outcome._classify(record, [NEW], [NEW])["status"], "repeat_failure")

    def test_absence_of_a_veto_is_not_evidence_of_quality_recovery(self):
        record = dict(control="old_best", batches=[dict(stable=True)], valid_outputs=True)
        for observed, prior in (([], [QUALITY]), ([], [OLD, QUALITY]), ([QUALITY], [OLD])):
            result = outcome._classify(record, observed, prior)
            self.assertEqual(result["status"], "unscored")
            self.assertTrue(result["clean_performance"])


class OriginalReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name)
        plan, cls.rows, cls.account = fx.build(root, regression=False)
        cls.entry = fx.priced(plan)
        _, cls.record = fx.history.observe(
            plan,
            *cls.rows[2:],
            prior=cls.rows[0],
            prior_coverage=cls.rows[1],
            accounting=cls.account,
        )
        cls.expected = fx.signed(cls.record, decision="retain")
        spec, paths = q.inputs(root)
        contract = q.quality.freeze(plan, cls.record, spec, paths)
        raw = q.execution(plan, cls.record, contract)
        proof = q.quality.replay(plan, cls.record, contract, q.digest(contract), paths, raw)
        cls.rejected = q.reviewed(cls.record, proof)

    def evaluate(self, expected, reasons, **kwargs):
        return outcome.evaluate(
            self.entry,
            kwargs.get("receipts", self.rows),
            kwargs.get("accounting", self.account),
            expected=expected,
            reasons=reasons,
        )

    def test_clean_full_pair_has_no_fixture_charges(self):
        result = self.evaluate(self.expected, [OLD])
        self.assertEqual(result["status"], "possible_false_hold")
        self.assertTrue(result["clean_performance"])
        self.assertIsNone(result["formal_ns"])
        self.assertIsNone(result["failure_ns"])
        self.assertEqual(result["matched_reasons"], [])

    def test_quality_rejection_independent_of_performance(self):
        result = self.evaluate(self.rejected, [QUALITY])
        self.assertEqual(result["status"], "repeat_failure")
        self.assertTrue(result["clean_performance"])
        self.assertEqual(result["matched_reasons"], [QUALITY])
        self.assertIsNone(result["formal_ns"])
        bad = deepcopy(self.rejected["quality"])
        bad["summary"]["verdict"] = "within_limits"
        with self.assertRaisesRegex(ValueError, "no verified"):
            self.evaluate(q.reviewed(self.record, bad), [QUALITY])

    def test_reject_incomplete_or_relabelled_trials(self):
        with self.assertRaisesRegex(ValueError, "full front"):
            self.evaluate(self.expected, [OLD], receipts=self.rows[:3])
        with self.assertRaisesRegex(ValueError, "hold reasons"):
            self.evaluate(self.expected, ["arbitrary"])
        with self.assertRaisesRegex(ValueError, "price differs"):
            self.evaluate(self.expected, [OLD], accounting=dict(self.account, price={}))
        with self.assertRaisesRegex(ValueError, "independent review"):
            self.evaluate(dict(self.expected, review_sha256=q.digest("other")), [OLD])
        changed = dict(self.record, charged_ns=self.record["charged_ns"] + 1)
        with self.assertRaisesRegex(ValueError, "historical section costs"):
            self.evaluate(fx.signed(changed, decision="retain"), [OLD])
        changed["section_costs"] = dict(changed["section_costs"], other_ns=1)
        with self.assertRaisesRegex(ValueError, "replayed outcome"):
            self.evaluate(fx.signed(changed, decision="retain"), [OLD])


if __name__ == "__main__":
    unittest.main()
