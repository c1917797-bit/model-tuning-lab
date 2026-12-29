"""Actual local model calls on a synthetic corpus. No production prompt or engine."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


class CpuRewrite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
        cls.addClassCleanup(sys.path.pop, 0)
        import switch_rewrite_cpu as cpu

        cls.cpu = cpu
        cls.calls = Counter()
        cls.sample = {}
        forward, compare, audit = cpu._forward, cpu._compare, cpu._audit

        def watch_forward(model, ids, cache=None):
            cls.calls[len(ids), len(ids[0]), cache is not None] += 1
            return forward(model, ids, cache)

        def watch_compare(tokens, kv, expected, step):
            if len(tokens) == 5 and step == 2 and "kv" not in cls.sample:
                cls.sample["kv"] = (tokens, kv, expected, step)
            return compare(tokens, kv, expected, step)

        def watch_audit(group, times, answers):
            if len(group["requests"]) == 16 and "window" not in cls.sample:
                cls.sample["window"] = (group, times, answers)
            return audit(group, times, answers)

        # Observe one real capture. Keep all inference and validation in place.
        with (
            patch.object(cpu, "_forward", watch_forward),
            patch.object(cpu, "_compare", watch_compare),
            patch.object(cpu, "_audit", watch_audit),
        ):
            cls.report = cpu.diagnose()

    def test_true_fixed_width_forward_and_single_row_recomputation(self):
        rows = self.report
        self.assertEqual((rows["primary_rows"], rows["supplemental_rows"]), (80, 1))
        groups = {1: 648, 5: 136, 8: 88, 16: 48}
        self.assertEqual(rows["groups_by_width"], groups)
        expected = Counter()
        for width, n in groups.items():
            # Both arms prefill. One replays the entire prefix and one uses KV.
            expected[width, 10, False] += n
            expected[width, 11, False] += n // 2
            expected[width, 12, False] += n // 2
            expected[width, 1, True] += n
        for length in (10, 11, 12):
            expected[1, length, False] += 81
        self.assertEqual(self.calls, expected)
        self.assertTrue(rows["output_consistent"])
        self.assertGreater(rows["distinct_answers"], 1)
        self.assertEqual(rows["generated_slots"], 2800)
        self.assertEqual(rows["token_events"], 8400)
        self.assertEqual(rows["stream_windows_checked"], 2760)
        self.assertEqual(rows["kv_tensors_checked"], 16800)
        self.assertLessEqual(rows["max_kv_abs"], 1e-5)

    def test_per_slot_kv_and_output_drift_are_detected(self):
        tokens, kv, expected, step = self.sample["kv"]
        self.assertEqual(tuple(kv.shape), (5, 2, 12, 8))
        for side in (0, 1):
            changed = kv.clone()
            changed[-1, side, -1, 0] += 0.1
            with self.assertRaisesRegex(ValueError, "KV drift"):
                self.cpu._compare(tokens, changed, expected, step)
        with self.assertRaisesRegex(ValueError, "output drift"):
            self.cpu._compare([tokens[0] ^ 1, *tokens[1:]], kv, expected, step)

    def test_buffered_clock_and_wrong_slot_summary_fail(self):
        group, times, answers = self.sample["window"]
        for field in ("first_ns", "last_ns", "input_tokens", "answer_sha256", "finish"):
            copy = deepcopy(group)
            row = copy["requests"][-1]
            row[field] = dict(
                first_ns=times[-1][0],
                last_ns=times[1][1],
                input_tokens=1,
                answer_sha256=self.cpu.digest("unrelated"),
                finish="stop",
            )[field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.cpu._audit(copy, times, answers)

    def test_no_production_scope_or_raw_stream_in_report(self):
        report = self.report
        self.assertEqual(report["scope"], "cpu_diagnostic")
        self.assertTrue(report["synthetic"])
        self.assertEqual(report["finish"], "length")
        self.assertEqual(report["runtime"]["device"], "cpu")
        for key in (
            "front_gate",
            "performance_evidence",
            "service_evidence",
            "production_corpus_used",
            "deployment_permitted",
        ):
            self.assertIs(report[key], False)
        public = json.dumps(report, allow_nan=False)
        for key in ("<|im_start|>", "token_id", "input_ids", "answer_sha256", "first_ns"):
            self.assertNotIn(key, public)
        plan, _ = self.cpu._plan(report["runtime"], self.cpu._samples())
        fake = dict(plan, scope="offline_engine")
        with self.assertRaises(ValueError):
            self.cpu.metrics.check_plan(fake)
        activate = self.cpu._activate(None, plan, {}, {}, [], {})
        with (
            self.assertRaisesRegex(ValueError, "CPU diagnostic only"),
            activate("old_best", plan["arms"]["old_best"], self.cpu.digest("sid")),
        ):
            self.fail("placeholder arm executed")


if __name__ == "__main__":
    unittest.main()
