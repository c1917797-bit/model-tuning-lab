"""Synthetic identities and byte streams only. No corpus, real engine or history files."""

from contextlib import contextmanager
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch
from uuid import UUID

import switch_rewrite_capture_cases as toys
import switch_rewrite_task_cases as tasks

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_rewrite_history as history

capture, budget, digest = toys.collector, tasks.budget, toys.digest


def previous(*ids, quality=False):
    proofs = [history.separation.fingerprint(x) for x in ids]
    row = dict(observation=dict(proofs=[] if quality else proofs, groups=[]))
    if quality:
        row["quality"] = dict(proofs=proofs)
    return history.PriorExecutions(dict(reviews=[row]))


class PriorGuard(unittest.TestCase):
    def setUp(self):
        self.plan, self.raw = toys._sample()
        for arm in self.plan["arms"].values():
            arm["execution_schema"] = capture.execution.SCHEMA
        self.name = capture.metrics.CONTROL
        self.arm = self.plan["arms"][self.name]
        self.groups = self.plan["batches"][0]["groups"][:1]

    def test_nonce_and_both_purpose_aliases_block_before_activation(self):
        value = UUID(int=1)
        nonce = digest(value.hex)
        for purpose in ("benchmark", "msprof"):
            aliases = [
                capture.metrics.sample_id(digest(self.arm), p, nonce)
                for p in ("benchmark", "msprof")
            ]
            for old in [nonce, *aliases]:
                activate = Mock(side_effect=AssertionError("must not activate"))
                with (
                    self.subTest(purpose=purpose, old=old),
                    patch.object(capture.uuid, "uuid4", return_value=value),
                    self.assertRaisesRegex(ValueError, "previous fixed-batch"),
                ):
                    capture._arm(
                        self.plan,
                        self.name,
                        self.groups,
                        self.raw,
                        activate,
                        set(),
                        10**9,
                        purpose=purpose,
                        _previous_runs=previous(old),
                    )
                activate.assert_not_called()

    def test_collect_next_stops_reused_proof_before_generation_and_releases(self):
        # Isolate dispatch from corpus, quote and source reviews. Keep their real
        # private fingerprint index, task reconciliation and live checks in line.
        old = digest("prior activation")
        settings = digest("settings")
        self.plan["preflight"] = dict(
            engine_inputs_checked=False, settings_sha256={self.name: settings}, tokens={"new": {}}
        )
        args = dict(plan=self.plan, price={}, limit_ns=10, history_reserves={"reviews": []})
        manifest = tasks.register(args, 10)
        quote = dict(
            stage_ns={key: dict(batches=1, coverage=1) for key in ("front", "comparison")},
            batches=[dict(batch=n) for n in capture.metrics.WIDTHS],
        )
        original = budget.account

        def diagnostic(*args, **kwargs):
            report = original(*args, **kwargs)
            self.assertTrue(all(b["summary"] is None for b in report["cost_variance"]["batches"]))
            self.assertEqual(report["reasons"], ["diagnostic_only"])
            self.assertFalse(report["eligible_for_review"])
            return dict(report, eligible_for_review=True)

        calls = []

        @contextmanager
        def activate(name, spec, sid):
            with toys.cpu_activate(name, spec, sid) as (active, _):
                active.update(
                    activation_sha256=old,
                    settings_sha256=settings,
                    measurement_purpose="benchmark",
                    read_execution=self.fail,
                )
                calls.append(active)
                yield active, generate

        for quality in (False, True):
            calls.clear()
            generate = Mock(side_effect=AssertionError("must not generate"))
            idx = previous(old, quality=quality)
            with (
                self.subTest(quality=quality),
                patch.object(sys, "path", [SCRIPTS, *sys.path]),
                patch.object(budget, "_prior_executions", return_value=idx),
                patch.object(budget, "account", side_effect=diagnostic),
                patch.object(budget.cost, "estimate", return_value=quote),
                patch.object(budget.workload, "check"),
                patch.object(budget.workload, "corpus", return_value=self.raw),
                patch.object(budget.prep, "check"),
                self.assertRaisesRegex(ValueError, "fixed batch failed"),
            ):
                budget.collect_next(
                    **args, activate=activate, task_manifest=manifest, task_sha256=digest(manifest)
                )
            self.assertEqual(generate.call_count, 0)
            self.assertEqual(len(calls), 1)
            self.assertTrue(calls[0]["released"])

    def test_relabelled_group_stops_before_the_next_batch_and_releases(self):
        # Isolate a validated worker group from wall-clock and trace construction.
        # This history has no reused sample or activation ID.
        row = dict(start_ns=123, requests=[dict(first_ns=130)], execution={"ranks": [1]})
        history_index = previous()
        history_index.groups.add(history.separation._group(row))
        calls = []

        @contextmanager
        def activate(name, spec, sid):
            with toys.cpu_activate(name, spec, sid) as (active, generate):
                active.update(
                    measurement_purpose="benchmark", read_execution=lambda i: row["execution"]
                )
                calls.append(active)
                yield active, generate

        with (
            patch.object(capture.time, "perf_counter_ns", return_value=140),
            patch.object(capture, "_group", return_value=dict(row)) as group,
            patch.object(capture.execution, "check_group", return_value=(0,)) as checked,
            self.assertRaisesRegex(ValueError, "previous fixed-batch"),
        ):
            capture._arm(
                self.plan,
                self.name,
                self.groups * 2,
                self.raw,
                activate,
                set(),
                10**9,
                _previous_runs=history_index,
            )
        self.assertEqual((group.call_count, checked.call_count), (1, 1))
        self.assertTrue(calls[0]["released"])

    def test_fresh_arm_and_current_blocklist_still_work(self):
        plan, raw = toys._sample()
        args = plan, self.name, self.groups, raw, toys.cpu_activate
        idx = previous(digest("different"))
        with patch.object(capture.uuid, "uuid4", return_value=UUID(int=1)):
            row = capture._arm(*args, set(), 10**9, _previous_runs=idx)
            self.assertEqual(len(row["groups"]), 1)
            with self.assertRaisesRegex(ValueError, "activation reuse"):
                capture._arm(*args, {row["activation_sha256"]}, 10**9, _previous_runs=idx)
            self.assertEqual(
                capture._arm(*args, set(), 10**9)["sample_sha256"], row["sample_sha256"]
            )
