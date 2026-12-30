"""First-step counterexamples independent of timing and physical devices."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_onset_audit as audit
    import switch_onset_feedback as feedback
    import switch_onset_policy as policy
    import switch_onset_trial as t
    from switch_trial import digest


def rows(patched=(600, 100, 10), alternative=(700, 100, 10)):
    def times(prefill, first, sel):
        return policy.durations(
            dict(prefill_ns=prefill, steps_ns=[first] + [100] * 7), prefill // 4, sel
        )

    return [
        dict(
            worker=i,
            block=b,
            order=[t.trial.ARMS[j] for j in t.trial.controls.SQUARE[(i + b) % 4]],
            times=dict(
                native=times(1000, 100, 10),
                repeat=times(1000, 100, 10),
                patched=times(*patched),
                placebo=times(*alternative),
            ),
        )
        for i in range(2)
        for b in range(8)
    ]


def fixture(limit=8):
    patch_cuts = [8, 8] if limit == 8 else [5, 5, 5, 1]
    designs = [
        dict(
            batch=1,
            limit=limit,
            input=f"{f}-1",
            family=f,
            native=[limit] + [1] * (24 - limit),
            patched=patch_cuts + [1] * 8,
        )
        for f in t.decode.FAMILIES
    ]
    history = dict(choices=[dict(batch=1, limit=limit, action="review_patch")], findings=[])
    return dict(cells=designs), history


class OnsetReview(unittest.TestCase):
    def test_selection_cost_must_not_be_attributed_to_a_faster_forward(self):
        for selection, expected in ((40, "inspect_selection"), (18, "inspect_both_components")):
            item = dict(
                input="distinct-1",
                limit=8,
                batch=1,
                cross=dict(
                    source=dict(status="consistent_slowdown"), executor=dict(status="inconclusive")
                ),
                direct=policy.compare(rows((600, 120, selection)), False),
            )
            result = feedback.diagnose(item, dict(guards=[]))
            self.assertTrue(result["stable_slowdown"])
            self.assertEqual(result["action"], expected)
            if selection == 40:
                self.assertEqual(result["forward_added_ns"], -10)
                self.assertEqual(result["supported_components"], ["selection"])

    def test_reversed_second_square_is_not_a_stable_regression(self):
        data = rows((600, 120, 10))
        for row in data:
            if row["block"] >= 4:
                step = [101, 101, 90, 90][row["block"] - 4]
                row["times"]["patched"] = policy.durations(
                    dict(prefill_ns=600, steps_ns=[step] + [100] * 7), 100, 10
                )
        panel = policy.compare(data, False)
        self.assertTrue(feedback._supported(panel["original"]["metrics"]["first"], True))
        item = dict(
            input="distinct-1",
            limit=8,
            batch=1,
            cross=dict(source=dict(status="inconclusive"), executor=dict(status="inconclusive")),
            direct=panel,
        )
        result = feedback.diagnose(item, dict(guards=[]))
        self.assertEqual(result["square_first_drops"], [-0.2, 0.045])
        self.assertFalse(result["stable_slowdown"])
        self.assertEqual(result["action"], "repeat_first_step")

    def test_hot_tail_is_not_necessarily_a_cache_or_executor_defect(self):
        def report(source, executor):
            return dict(
                batch=1,
                limit=8,
                input="distinct-1",
                cross=dict(source=dict(status=source), executor=dict(status=executor)),
                direct=policy.compare(rows((600, 120, 10), (750, 100, 10)), False),
            )

        prior = dict(guards=["first"])
        sample = report("inconclusive", "direction_conflict")
        advice = feedback.diagnose(sample, prior)
        self.assertEqual(advice["action"], "inspect_tail_cost")
        self.assertTrue(advice["split_improves_first"])
        self.assertFalse(advice["split_supported"])
        self.assertEqual((advice["selection_added_ns"], advice["forward_added_ns"]), (0, 20))
        for source, executor, expected in (
            ("interaction", "inconclusive", "inspect_interaction"),
            ("consistent_slowdown", "inconclusive", "inspect_source"),
            ("inconclusive", "consistent_slowdown", "inspect_executor"),
        ):
            self.assertEqual(feedback.diagnose(report(source, executor), prior)["action"], expected)
        sample["direct"] = policy.compare(rows((600, 100, 10), (600, 100, 10)), True)
        note = feedback.diagnose(sample, prior)
        self.assertEqual(note["action"], "repeat_first_step")
        self.assertIsNone(note["split_first_drop"])

    def test_diagnostic_cannot_claim_business_credit(self):
        raw = dict(
            scope="tiny_qwen3_next_cpu",
            synthetic=True,
            query_rewrite_measured=False,
            device_requested=False,
            service_evidence=False,
            deployment_permitted=False,
            business_requests_credited=0,
            required_workload=dict(rows=357),
        )
        for k in (
            "query_rewrite_measured",
            "business_requests_credited",
            "device_requested",
            "service_evidence",
            "deployment_permitted",
        ):
            with self.subTest(field=k), self.assertRaisesRegex(ValueError, "scope"):
                feedback.summarize(
                    dict(report=dict(raw, **{k: 1})),
                    dict(required_workload=raw["required_workload"]),
                )

    def test_select_whole_strata_and_do_not_invent_a_second_arm(self):
        for limit, expected in [(5, [5, 5, 5, 1]), (8, [8, 7, 1])]:
            design, history = fixture(limit)
            before = deepcopy(design)
            cells = audit.select(design, history)
            self.assertEqual(len(cells), 2)
            self.assertEqual(before, design)
            self.assertEqual(cells[0]["tail"], expected + [1] * 8)
            self.assertEqual(len(list(t.descriptors(dict(cells=cells), t.DIRECT[0]))), 72)
            self.assertEqual(len(list(t.descriptors(dict(cells=cells), t.PROFILE))), 8)
            self.assertEqual(
                len(
                    list(t.decode.descriptors(t.alignment_plan(dict(cells=cells)), t.decode.CHECK))
                ),
                4 if limit == 5 else 6,
            )
        design["cells"].pop()
        with self.assertRaises(ValueError):
            audit.select(design, history)

    def test_measurement_subintervals_are_nested(self):
        row = dict(stamps=[1, 1001] + [1101 + 100 * j for j in range(8)], tail=801, selected=1011)
        data, clock = audit._direct(row, 0)
        self.assertEqual(
            (data["total"], data["first"], data["tail"], data["forward"], clock),
            (1800, 100, 200, 90, 1801),
        )
        for key, val in (
            ("selected", 1001),
            ("selected", 1101),
            ("tail", 1),
            ("tail", 1001),
            ("tail", True),
        ):
            with self.subTest(key=key, val=val), self.assertRaises(ValueError):
                audit._direct(dict(row, **{key: val}), 0)
        with self.assertRaises(ValueError):
            audit._cross(dict(stamps=[clock, clock + 10]), clock)

    def test_fast_first_step_can_be_more_expensive_overall(self):
        result = policy.compare(rows((600, 120, 10), (1080, 80, 10)), False)
        self.assertIn("first", result["original"]["veto"])
        self.assertTrue(result["original"]["total_supported"])
        self.assertFalse(result["original"]["passed"])
        self.assertGreater(result["tail"]["metrics"]["first"]["median_drop"], 0)
        self.assertFalse(result["tail"]["passed"])
        self.assertFalse(result["tail_vs_original"]["passed"])
        for key in ("original", "tail", "tail_vs_original"):
            added = result[key]["costs"]["mean_added_ns"]
            self.assertEqual(added["first"], added["selection"] + added["forward"])
            self.assertEqual(added["total"], added["prefill"] + added["decode"])

    def test_unchanged_split_counts_once_and_pooled_median_cannot_hide_a_bad_square(self):
        data = rows((600, 100, 10), (600, 100, 10))
        for row in data:
            if row["block"] >= 4:
                for arm in ("patched", "placebo"):
                    row["times"][arm] = policy.durations(
                        dict(prefill_ns=600, steps_ns=[108] + [100] * 7), 200, 10
                    )
        result = policy.compare(data, True)
        self.assertIsNone(result["tail"])
        original = result["original"]
        self.assertEqual(original["metrics"]["total"]["wins"], 16)
        self.assertEqual(original["veto"], [])
        self.assertEqual([panel["passed"] for panel in original["panels"]], [True, False])
        self.assertFalse(original["passed"])
        with self.assertRaises(ValueError):
            policy.compare(data[1:] + [data[-1]], True)

    def test_choose_never_promotes_a_reversal(self):
        cells = audit.select(*fixture())
        for c in cells:
            c["direct"] = policy.compare(rows((600, 100, 10), (470, 100, 10)), False)
        promoted = policy.choose(cells)
        self.assertEqual(promoted["action"], "review_patch")
        self.assertEqual(promoted["cuts"], cells[0]["tail"])
        for c in cells:
            c["prior_action"] = "inspect_reversal"
        held = policy.choose(cells)
        self.assertEqual(held["action"], "review_tail_experiment")
        self.assertEqual(held["cuts"], cells[0]["native"])
        with self.assertRaises(ValueError):
            policy.choose(cells[:1])
        cells[1]["direct"] = policy.compare(rows((950, 120, 10), (1050, 100, 10)), False)
        self.assertEqual(policy.choose(cells)["action"], "retain_native")

    def test_wrong_token_or_cache_rejected(self):
        cell = audit.select(*fixture())[0]
        answers = {"distinct-1": [list(range(24))]}
        identity = audit._identity(cell, answers, "np")
        self.assertEqual(identity["token"], digest([[15]]))
        self.assertEqual(identity["answers"], digest([[16]]))
        self.assertEqual(identity["dispatch"], [0, 2])
        profiles = {1: {}}
        prof = dict(before={"key": 0}, after={"key": 1})
        r = dict(
            profile=prof, before=digest(prof["before"]), after=digest(prof["after"]), max_abs=0.0
        )
        with patch.object(audit.t.cache, "validate", return_value={}):
            audit._trace(r, 1, "nn", profiles, 1)
            with self.assertRaisesRegex(ValueError, "executor changed"):
                audit._trace(dict(r, max_abs=1e-8), 1, "np", profiles, 1)
            with self.assertRaisesRegex(ValueError, "unbound"):
                audit._trace(dict(r, before=r["after"]), 1, "np", profiles, 1)
