"""Synthetic CPU clocks check receipt integrity, never model or service performance."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from switch_rewrite_metrics_cases import sample_plan

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_prefill_audit as audit
    import switch_prefill_costs as costs
    import switch_prefill_trial as trial
    import switch_query_rewrite as rewrite
    from switch_trial import digest


def fixture():
    native = [7] + [1] * 10
    previous = [6, 6, 4, 1]
    cell = dict(
        batch=1, limit=7, native=native, repeat=native, placebo=previous, patched=[7, 7, 2, 1]
    )
    pins = {k + "_sha256": digest(k) for k in ("manifest", "patch", "kernel", "source")}
    plan = dict(
        package=pins,
        cells=[cell],
        before=[
            dict(batch=1, limit=7, action="review_patch", cuts=previous),
            dict(batch=1, limit=16, action="retain_native", cuts=[16, 1]),
        ],
    )
    answers = {str(b): digest([b]) for b in trial.BATCHES}
    workers = {}
    for pid, mode in enumerate((*trial.TIMING, trial.DIAGNOSTIC), 11):
        entries = []
        hits = fallbacks = 0
        for seq, (c, block, arm) in enumerate(trial.descriptors(plan, mode)):
            cuts = c[arm]
            h, f = trial.dispatch(cuts) if arm in ("placebo", "patched") else (0, 0)
            hits += h
            fallbacks += f
            row = dict(
                batch=1,
                limit=7,
                block=block,
                arm=arm,
                cuts=list(cuts),
                dispatch=[h, f],
                answers=answers["1"],
                max_abs=0.0,
            )
            if mode == "profile":
                row["profile"] = {"test": True}
            else:
                start = 1 + seq * 3000
                total = dict(native=1000, repeat=1000, placebo=1150, patched=1200)[arm]
                if block < 0:
                    total = 2200
                row["stamps"] = [start, start + total - 100, start + total]
            entries.append(row)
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
            mode=mode,
            plan_sha256=digest(plan),
            threads=1,
            pid=pid,
            answers=answers.copy(),
            rows=entries,
            activation=dict(
                pid=pid, hit=hits, fallback=fallbacks, active=True, restored=True, events=events
            ),
        )
    return plan, workers


class PrefillPanel(unittest.TestCase):
    def summarize(self, plan, workers):
        # Trace structure and wall-clock reconstruction are exercised in the costs suite.
        observed = dict(
            wall_ns=1000000, exclusive_ns=dict(history_copy=15, other=999985), last=dict(wall_ns=25)
        )
        with patch.object(costs, "validate", return_value=observed):
            return audit.summarize(plan, workers)

    def test_fewer_calls_can_take_longer(self):
        plan, workers = fixture()
        frozen = deepcopy(workers)
        report = self.summarize(plan, workers)
        self.assertEqual(workers, frozen)
        self.assertEqual((report["pairs"], report["distinct_profiles"]), (8, 3))
        measured = report["results"][0]
        self.assertEqual(measured["median_ns"]["native"]["total_ns"], 1000)
        self.assertEqual(measured["median_ns"]["patched"]["total_ns"], 1200)
        self.assertEqual(measured["selected_arm"], "native")
        self.assertEqual(report["choices"][0]["cuts"], plan["cells"][0]["native"])
        self.assertFalse(report["choices"][1]["timed"])
        for flag in (
            "service_evidence",
            "deployment_permitted",
            "device_requested",
            "operator_generated",
            "quality_accepted",
            "default_enabled",
        ):
            self.assertIs(report[flag], False)

    def test_synthetic_pairs_cannot_fill_the_original_query_rewrite_matrix(self):
        cpu = self.summarize(*fixture())
        self.assertIs(cpu["synthetic"], True)
        workload = rewrite.plan(sample_plan()["arms"], scope="fixture")
        # Exercise the actual corpus planner and both receipt gates, without inference.
        with self.assertRaises(ValueError):
            rewrite.report(workload, cpu, cpu)
        for section in ("batches", "coverage"):
            mislabeled = dict(cpu, control="new_native", section=section)
            with (
                self.subTest(section=section),
                self.assertRaisesRegex(ValueError, "receipt fields"),
            ):
                rewrite.verify(workload, mislabeled, section=section)
        info = rewrite.inspect()
        self.assertIs(info["timing_measured"], False)
        for row in info["fixed_batch_matrix"]:
            self.assertEqual(row["required_main"] + row["required_tail"], 357)
            for arm in ("new_native", "old_best"):
                self.assertEqual(row[arm]["status"], "unmeasured")

    def test_clock_and_warmup_metadata(self):
        for stamps in (
            [1, 1, 3],
            [0, 2, 3],
            [1, 3, 2],
            [True, 2, 3],
            [1, 2, 2**63],
            [1, 2],
            [1, 2, 3.0],
        ):
            with self.subTest(stamps=stamps), self.assertRaises(ValueError):
                audit._stamp(stamps, 0)
        plan, workers = fixture()
        r = workers["clock0"]["rows"]
        r[1]["stamps"][0] = r[0]["stamps"][-1]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            self.summarize(plan, workers)

    def test_order_dispatch_and_numerical_evidence(self):
        for field, value in (
            ("block", 0),
            ("arm", "unknown"),
            ("max_abs", float("nan")),
            ("max_abs", 1),
            ("answers", "a" * 64),
            ("cuts", [16, 1]),
            ("dispatch", [1, 0]),
            ("extra", 1),
        ):
            plan, workers = fixture()
            workers["clock1"]["rows"][0][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "timing arm"):
                self.summarize(plan, workers)

    def test_missing_and_mixed_workers(self):
        for issue in (
            "threads",
            "process",
            "plan",
            "activation",
            "rollback",
            "partial",
            "profile",
            "answers",
        ):
            plan, workers = fixture()
            worker = workers["clock1"]
            if issue == "threads":
                worker["threads"] = True
            elif issue == "process":
                worker["pid"] = workers["clock0"]["pid"]
            elif issue == "plan":
                worker["plan_sha256"] = digest("different")
            elif issue == "activation":
                worker["activation"]["events"][2]["hit"] = 0
            elif issue == "rollback":
                workers["profile"]["activation"]["restored"] = False
            elif issue == "partial":
                worker["rows"].pop()
            elif issue == "profile":
                del workers["profile"]
            else:
                worker["answers"]["16"] = digest("other")
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                self.summarize(plan, workers)
