"""Audit synthetic greedy worker records without running model inference."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from switch_prefill_choice_cases import observation
from switch_decode_metrics_cases import samples

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_decode_audit as audit
    import switch_decode_feedback as feedback
    import switch_decode_trial as worker
    import switch_query_rewrite as rewrite
    from switch_trial import digest


def fixture():
    pins = {k + "_sha256": digest(k) for k in ("manifest", "patch", "kernel", "source")}
    plan = dict(
        package=pins,
        required_workload=rewrite.inspect(),
        cells=[
            dict(
                input=f"{family}-1",
                family=family,
                batch=1,
                limit=8,
                previous="review_patch",
                native=[8] + [1] * 16,
                patched=[8, 8] + [1] * 8,
            )
            for family in worker.FAMILIES
        ],
    )
    answers = {k: [[1] * 24 for _ in prompts] for k, prompts in worker.subjects().items()}
    workers = {}
    for pid, mode in enumerate(worker.MODES, 1):
        hits = fallbacks = 0
        rows = []
        for i, (cell, block, arm) in enumerate(worker.descriptors(plan, mode)):
            key = cell["input"]
            active, cuts = worker.program(cell, arm)
            h, f = worker.trial.dispatch(cuts) if active else (0, 0)
            hits += h
            fallbacks += f
            row = dict(
                input=key,
                block=block,
                limit=8,
                arm=arm,
                cuts=list(cuts),
                dispatch=[h, f],
                answers=digest(answers[key]),
            )
            if mode == worker.CHECK:
                row["alignment"] = observation(1, cuts)
            else:
                row["max_abs"] = 0.0
                if mode == worker.trial.DIAGNOSTIC:
                    row["profile"] = {}
                else:
                    start = 1 + i * 3000
                    end = start + (700 if active else 1200)
                    row["stamps"] = [start] + [end + 100 * j for j in range(9)]
            rows.append(row)
        events = [
            dict(
                **pins,
                kind="prefill",
                role="cpu-worker",
                pid=pid,
                event="MST_PREFILL_" + name,
                hit=h,
                fallback=f,
            )
            for name, h, f in (
                ("ACTIVE", 0, 0),
                ("FALLBACK", 0, 1),
                ("HIT", 1, 2),
                ("ROLLBACK", hits, fallbacks),
            )
        ]
        workers[mode] = dict(
            pid=pid,
            mode=mode,
            threads=1,
            plan_sha256=digest(plan),
            answers=deepcopy(answers),
            rows=rows,
            rollback={k: dict(answers=digest(v), max_abs=0.0) for k, v in answers.items()},
            activation=dict(
                pid=pid, active=True, restored=True, hit=hits, fallback=fallbacks, events=events
            ),
        )
    return plan, workers


class DecodeReview(unittest.TestCase):
    def test_leave_one_block_out_locates_a_fragile_pass_without_new_votes(self):
        rows = samples()
        for i, row in enumerate(rows):
            for arm in ("patched", "placebo"):
                row["times"][arm]["steps_ns"][0] = 105 if i < 4 else 104
        decision = audit.metrics.decide(rows)
        self.assertTrue(decision["passed"])
        record = dict(
            input="shared-1", batch=1, limit=5, previous="review_patch", decision=decision
        )
        blocks = {("shared-1", 5): dict(enumerate(rows))}
        note = feedback.explain(dict(results=[record]), blocks)[0]
        self.assertTrue(note["fragile_pass"])
        self.assertEqual(
            note["leave_one_block_out"]["first"], dict(min_drop=-0.05, max_drop=-0.04, flagged=4)
        )
        self.assertEqual(note["leave_one_block_out"]["last"]["flagged"], 0)
        self.assertEqual(note["action"], "review_only")
        self.assertTrue(decision["passed"])

    def test_native_variability_changes_followup_without_waiving_veto(self):
        rows = samples()
        for row in rows:
            for arm in ("patched", "placebo"):
                row["times"][arm]["steps_ns"][0] = 110
            row["times"]["repeat"]["steps_ns"][0] = 112
        blocks = {("shared-1", 7): dict(enumerate(rows))}
        for expected in ("repeat_clocks", "inspect_decode"):
            result = audit.metrics.decide(rows)
            self.assertFalse(result["passed"])
            record = dict(
                input="shared-1", batch=1, limit=7, previous="recheck_last_step", decision=result
            )
            note = feedback.explain(dict(results=[record]), blocks)[0]
            self.assertEqual(note["action"], expected)
            self.assertEqual(
                note["guard_evidence"]["first"]["consistent"], expected == "inspect_decode"
            )
            for row in rows:
                row["times"]["repeat"]["steps_ns"][0] = 100

    def test_decoding_erases_gains_and_replay_rejects_mixed_pairs(self):
        rows = samples()
        for row in rows:
            for arm in ("patched", "placebo"):
                row["times"][arm] = dict(prefill_ns=400, steps_ns=[220] * 8)
        phase = feedback._phases(rows)
        self.assertEqual((phase["native_phase"], phase["patch_phase"]), ("prefill", "decode"))
        self.assertTrue(phase["shifted"])
        self.assertEqual(phase["offset_blocks"], 8)
        self.assertEqual(phase["prefill_saved_ns"], 8 * 800)
        self.assertEqual(phase["decode_added_ns"], 8 * 960)
        self.assertEqual(phase["net_saved_ns"], -8 * 160)
        record = dict(
            input="distinct-1",
            batch=1,
            limit=8,
            previous="review_patch",
            decision=audit.metrics.decide(rows),
        )
        blocks = {("distinct-1", 8): dict(enumerate(rows))}
        result = feedback.explain(dict(results=[record]), blocks)
        self.assertEqual(result[0]["action"], "inspect_decode")
        for row in rows:
            row["times"]["patched"]["steps_ns"] = [50] * 8
        with self.assertRaisesRegex(ValueError, "different phase evidence"):
            feedback.explain(dict(results=[record]), blocks)

    def test_no_shift_claim_on_uncertain_phase(self):
        rows = samples()
        for row in rows[:3]:
            row["times"]["native"]["prefill_ns"] = 100
        phase = feedback._phases(rows)
        self.assertEqual(phase["native_phase"], "mixed")
        self.assertFalse(phase["shifted"])
        self.assertEqual(phase["offset_blocks"], 0)

    def score(self, plan, workers):
        # The cost suite covers the real profiler and event reconstruction separately.
        phase = dict(wall_ns=100, exclusive_ns=dict(recurrence=40, other=60))
        with patch.object(audit.costs, "validate", return_value=dict(prefill=phase, decode=phase)):
            return audit.summarize(plan, workers)

    def test_strata_are_deterministic_and_independent(self):
        table = worker.subjects()
        self.assertEqual(table, worker.subjects())
        self.assertEqual(len(table), 8)
        self.assertEqual(len({tuple(row) for values in table.values() for row in values}), 60)
        for b in worker.BATCHES:
            for family, count in (("distinct", b), ("shared", 1)):
                rows = table[f"{family}-{b}"]
                self.assertEqual(len({tuple(r[:12]) for r in rows}), count)
                self.assertEqual(len(rows), b)
                self.assertTrue(all(len(r) == 16 and all(0 <= v < 128 for v in r) for r in rows))

    def test_replay_two_independent_families(self):
        plan, workers = fixture()
        before = deepcopy(workers)
        report = self.score(plan, workers)
        self.assertEqual(workers, before)
        self.assertEqual((report["pairs"], report["distinct_profiles"]), (16, 4))
        self.assertEqual(report["outcomes"], dict(review_patch=1))
        self.assertEqual(report["choices"][0]["cuts"], plan["cells"][0]["patched"])
        self.assertEqual(report["business_requests_credited"], 0)
        workload = report["required_workload"]
        self.assertEqual(workload["rows"], 357)
        self.assertFalse(workload["timing_measured"])
        self.assertEqual([r["batch"] for r in workload["fixed_batch_matrix"]], [1, 5, 8, 16])
        for row in workload["fixed_batch_matrix"]:
            for arm in ("new_native", "old_best"):
                self.assertEqual(row[arm]["status"], "unmeasured")
        self.assertFalse(
            any(
                report[k]
                for k in (
                    "service_evidence",
                    "deployment_permitted",
                    "device_requested",
                    "query_rewrite_measured",
                    "quality_accepted",
                    "default_enabled",
                )
            )
        )

    def test_either_family_can_veto_and_no_negative_auto_promotion(self):
        plan, workers = fixture()
        rows = self.score(plan, workers)["results"]
        for r in rows:
            r["previous"] = "negative_control"
        self.assertEqual(audit.feedback(rows)[0]["action"], "inspect_reversal")
        for r in rows:
            r["previous"] = "review_patch"
        rows[1]["decision"] = dict(passed=False, reason="decode_regression")
        chosen = audit.feedback(rows)[0]
        self.assertEqual(chosen["action"], "retain_native")
        self.assertEqual(chosen["cuts"], rows[0]["native"])
        with self.assertRaises(ValueError):
            audit.feedback(rows[:1])
        rows[0]["patched"] = [16] + [1] * 8
        with self.assertRaises(ValueError):
            audit.feedback(rows)

    def test_malformed_or_substituted_evidence(self):
        for problem in (
            "pid",
            "greedy",
            "top",
            "cache",
            "gap",
            "clock",
            "shape",
            "overflow",
            "event",
            "restored",
            "drift",
        ):
            plan, w = fixture()
            first = w["clock0"]["rows"][0]
            align = w[worker.CHECK]["rows"][0]["alignment"]
            if problem == "pid":
                w["clock1"]["pid"] = w["clock0"]["pid"]
            elif problem == "greedy":
                w["clock1"]["answers"]["shared-16"][0][-1] = 2
            elif problem == "top":
                align["steps"][-3]["top1_changes"] = 1
            elif problem == "cache":
                align["steps"][-4]["cache_max_abs"]["2.recurrent"] = 0.1
            elif problem == "gap":
                w["clock0"]["rows"].pop()
            elif problem == "clock":
                first["stamps"].pop(4)
            elif problem == "shape":
                first["input"] = "wrong"
            elif problem == "overflow":
                first["stamps"][-1] = 2**63
            elif problem == "event":
                w["profile"]["activation"]["events"][-1]["hit"] = 0
            elif problem == "restored":
                w["profile"]["rollback"]["distinct-1"]["max_abs"] = 1.0
            else:
                first["max_abs"] = float("nan")
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                self.score(plan, w)

    def test_missing_or_different_shortlist(self):
        for problem in ("missing", "changed", "control"):
            timed = dict(
                results=[
                    dict(
                        batch=1,
                        limit=8,
                        action="review_patch",
                        reason="combined_improvement",
                        cuts=[8, 8, 1],
                    )
                ]
            )
            source = dict(
                cells=[
                    dict(
                        batch=1, limit=8, native=[8] + [1] * 9, patched=[8, 8, 1], placebo=[8, 8, 1]
                    )
                ]
            )
            prior = dict(
                candidates=[dict(batch=1, limit=8, cuts=[8, 8, 1], disposition="review_patch")]
            )
            if problem == "missing":
                source["cells"].clear()
            elif problem == "changed":
                prior["candidates"][0]["cuts"] = [16, 1]
            else:
                prior["candidates"].clear()
            with (
                patch.object(audit, "CONTROLS", {(1, 8)}),
                self.subTest(problem=problem),
                self.assertRaises(ValueError),
            ):
                audit.cells(timed, source, prior)
