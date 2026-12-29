"""True CPU model invocations. Keep private step and token events in memory."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


class CpuExecution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
        cls.addClassCleanup(sys.path.pop, 0)
        import switch_rewrite_step_cpu as diagnostic

        cls.module = diagnostic
        cls.calls = Counter()
        cls.records = {}
        cls.addClassCleanup(cls.records.clear)
        forward = diagnostic.cpu._forward
        capture = diagnostic._capture

        def watch_forward(model, ids, cache=None):
            cls.calls[len(ids), len(ids[0]), cache is not None] += 1
            return forward(model, ids, cache)

        def watch_capture(model, rows, refs, sample, activation, *, serial):
            hooks = tuple(model._forward_hooks)
            result = capture(model, rows, refs, sample, activation, serial=serial)
            cls.records[len(rows), serial] = (
                result[0],
                result[1],
                sample,
                activation,
                hooks == tuple(model._forward_hooks),
            )
            return result

        with (
            patch.object(diagnostic.cpu, "_forward", watch_forward),
            patch.object(diagnostic, "_capture", watch_capture),
        ):
            cls.report = diagnostic.diagnose()

    def test_equal_answers_do_not_prove_a_fixed_batch(self):
        self.assertEqual(self.report["serial_rejected"], [5, 8, 16])
        expected = Counter({(1, k, False): 16 for k in (10, 11, 12)})
        for width, summary in zip((1, 5, 8, 16), self.report["batches"]):
            self.assertEqual(summary["batch"], width)
            fixed, split = summary["fixed"], summary["serial"]
            self.assertTrue(fixed["verified"] and summary["output_consistent"])
            self.assertEqual(split["verified"], width == 1)
            self.assertEqual((fixed["prefill_calls"], fixed["decode_calls"]), (1, 2))
            self.assertEqual((split["prefill_calls"], split["decode_calls"]), (width, 2 * width))
            self.assertEqual(fixed["first_step_width"], width)
            self.assertEqual(split["first_step_width"], 1)
            self.assertEqual(self.records[width, False][1], self.records[width, True][1])
            self.assertTrue(self.records[width, False][4] and self.records[width, True][4])
            self.assertLessEqual(max(fixed["max_kv_abs"], split["max_kv_abs"]), 1e-5)
            expected[width, 10, False] += 1
            expected[width, 1, True] += 2
            expected[1, 10, False] += width
            expected[1, 1, True] += 2 * width
        self.assertEqual(self.calls, expected)

    def test_actual_execution_steps_bracket_token_delivery(self):
        identities = set()
        for (width, serial), (group, _, sample, activation, _) in self.records.items():
            identities.update((sample, activation))
            steps = group["execution"]["ranks"][0]["steps"]
            prev = group["start_ns"]
            for step in steps:
                self.assertLessEqual(prev, step["start_ns"])
                self.assertLess(step["start_ns"], step["end_ns"])
                prev = step["end_ns"]
            for i, row in enumerate(group["requests"]):
                j = 3 * i if serial else 0
                p, d1, d2 = steps[j : j + 3]
                slot = 0 if serial else i
                self.assertEqual(p["slots"][slot], [i, 10, 0, 1])
                self.assertEqual(d1["slots"][slot], [i, 0, 0, 1])
                self.assertEqual(d2["slots"][slot], [i, 0, 0, 1])
                self.assertLessEqual(p["end_ns"], row["first_ns"])
                self.assertLessEqual(row["first_ns"], d1["start_ns"])
                self.assertLessEqual(d2["end_ns"], row["last_ns"])
                self.assertLessEqual(row["last_ns"], row["end_ns"])
            if serial and width > 1:
                with self.assertRaisesRegex(
                    ValueError, "split first batch|rank used different inputs"
                ):
                    self.module._check(group, sample, activation)
            else:
                self.assertEqual(self.module._check(group, sample, activation), ((0, 0, 0),))
        self.assertEqual(len(identities), 16)

    def test_wrong_input_early_output_missing_slot_and_wrong_sample(self):
        group, _, sample, activation, _ = self.records[16, False]
        for field in ("input", "first_ns", "last_ns", "slots", "sample"):
            altered = deepcopy(group)
            steps = altered["execution"]["ranks"][0]["steps"]
            row = altered["requests"][-1]
            if field == "input":
                row["input_ids_sha256"] = sample
            elif field == "slots":
                steps[1]["slots"].pop()
            elif field == "sample":
                altered["execution"]["sample_sha256"] = activation
            else:
                row[field] = steps[0 if field == "first_ns" else -1]["end_ns"] - 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.module._check(altered, sample, activation)

    def test_only_aggregate_local_diagnostics_leave_the_capture(self):
        report = self.report
        self.assertEqual(report["scope"], "cpu_diagnostic")
        self.assertEqual(report["runtime"]["device"], "cpu")
        self.assertTrue(report["synthetic"])
        self.assertEqual(report["finish"], "length")
        for key in (
            "front_gate",
            "production_corpus_used",
            "performance_evidence",
            "service_evidence",
            "quality_evidence",
            "device_requested",
            "deployment_permitted",
        ):
            self.assertIs(report[key], False)
        text = json.dumps(report, allow_nan=False)
        for key in (
            "<|im_start|>",
            "first_ns",
            "last_ns",
            "end_ns",
            "input_ids",
            "token_id",
            "request_sha256",
            "sample_sha256",
            "activation_sha256",
        ):
            self.assertNotIn(key, text)


if __name__ == "__main__":
    unittest.main()
