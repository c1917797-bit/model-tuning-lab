"""Use the pinned physical rows and short synthetic callbacks. No model or service."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_auto_workload as auto


class Generator:
    def __init__(self, *, cost=200, mode=None):
        self.tick, self.cost, self.mode = 1, cost, mode
        self.widths, self.inputs = Counter(), []
        self.digests = {}

    def __call__(self, prompts, cap):
        width = len(prompts)
        i = self.widths[width]
        self.widths[width] += 1
        self.inputs.append(
            [self.digests.get(p) or self.digests.setdefault(p, auto._sha(p)) for p in prompts]
        )
        per_round = (auto.dataset.ROWS + width - 1) // width
        which, group = divmod(i, per_round)
        # Neither the large warmup nor the supplemental wall can inflate the headline rate.
        supplemental = group >= auto.dataset.COMMON // width
        duration = self.cost if which and not supplemental else 99_999
        self.tick += duration
        r = dict(text="private-output-only", token_count=2, stop=True, first_ns=duration // 2)
        if self.mode == "drift" and width == 5 and which == 3 and supplemental:
            r["text"] = "changed"
        if self.mode == "optimized":
            r["text"] = "other"
        if self.mode == "limit" and width == 16:
            r.update(stop=False, token_count=cap)
        if self.mode == "empty" and width == 8:
            r.update(text="", token_count=0)
        return [r.copy() for _ in prompts]

    def run(self, arm):
        with patch.object(auto, "time", SimpleNamespace(perf_counter_ns=lambda: self.tick)):
            return auto.acquire(arm, self)


class AutoWorkload(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.control = Generator()
        cls.data = {
            "old_native": Generator(cost=250).run("old_native"),
            "new_native": cls.control.run("new_native"),
            "new_optimized": Generator(cost=100).run("new_optimized"),
        }

    def test_exact_input_width_order_and_complete_warmup_and_repeats(self):
        plan = auto.dataset._workload(auto.dataset.corpus())
        expected = []
        for primary, tail in zip(plan["batches"], plan["coverage"]):
            expected += [
                [plan["prompts"][k] for k in g] for g in primary["groups"] + tail["groups"]
            ] * 4
        self.assertEqual(self.control.inputs, expected)
        self.assertEqual(sum(self.control.widths.values()), 1988)
        self.assertEqual(sum(len(x) for x in expected), 5780)
        self.assertEqual(len(self.control.digests), 335)

    def test_pooled_variance_and_primary_only_gain(self):
        report = auto.compare(self.data)
        self.assertTrue(report["passed"] and report["consistent_speedup"])
        self.assertFalse(
            report["service_evidence"] or report["performance_evidence"] or report["old_best"]
        )
        self.assertFalse(report["rank_steps_checked"] or report["deployment_permitted"])
        for i, b in enumerate(self.data["new_native"]["batches"]):
            self.assertEqual(b["batch"], (1, 5, 8, 16)[i])
            self.assertEqual(
                (b["main_rows"], b["tail_rows"], b["padding"]), (320, 37, (0, 3, 3, 11)[i])
            )
            self.assertEqual(b["pooled"]["requests"], 960)
            self.assertEqual(b["pooled"]["requests_per_s"], b["batch"] * 1e9 / 200)
            self.assertEqual(b["pooled"]["tokens_per_s"], b["batch"] * 2e9 / 200)
            self.assertEqual(b["variance"]["requests_per_s"], 0)
            self.assertEqual(b["pooled"]["ttft_p95_ms"], 0.0001)
            pair = report["pairs"]["new_native_to_new_optimized"][i]
            self.assertEqual(pair["requests_per_s"]["pooled_ratio"], 2)
            self.assertEqual(pair["tokens_per_s"]["pooled_ratio"], 2)
            self.assertIsNone(report["pairs"]["old_native_to_new_optimized"][i]["tokens_per_s"])
        public = json.dumps(self.data["new_native"])
        self.assertNotIn("private-output-only", public)
        self.assertNotIn("<|im_start|>", public)

    def test_tail_drift_empty_or_cap_stops_promotion(self):
        for mode, reason in (
            ("drift", "batch5.tail.output_drift"),
            ("empty", "batch8.primary.empty"),
            ("limit", "batch16.primary.truncated"),
        ):
            arm = Generator(mode=mode).run("new_optimized")
            self.assertIn(reason, arm["reasons"])
            self.assertFalse(arm["passed"])
        report = auto.compare(
            dict(self.data, new_optimized=Generator(mode="optimized").run("new_optimized"))
        )
        self.assertIn("batch16.optimized_output_drift", report["reasons"])
        self.assertTrue(report["veto"])
        self.assertFalse(report["consistent_speedup"])

    def test_clock_out_of_bounds_bad_token_count_or_mutated_inputs_rejected(self):
        for fault in ("time", "bool", "drop", "mutate"):

            def invalid(prompts, cap):
                row = dict(first_ns=1, token_count=2, stop=True, text="ok")
                if fault == "time":
                    row["first_ns"] = 2**63
                elif fault == "bool":
                    row["token_count"] = True
                elif fault == "drop":
                    return []
                else:
                    prompts[0] = "changed"
                return [row]

            with self.subTest(fault=fault), self.assertRaises(ValueError):
                auto.acquire("new_native", invalid)

    def test_reject_stale_summary_and_incomplete_padding(self):
        for field in ("summary", "padding", "duplicate"):
            rec = deepcopy(self.data["old_native"])
            if field == "summary":
                rec["batches"][0]["median"]["requests_per_s"] *= 2
            elif field == "padding":
                rec["measurements"][-1][-1][-1]["rows"].pop()
            else:
                rec = self.data["new_native"]
            with self.subTest(field=field), self.assertRaises(ValueError):
                auto.compare(dict(self.data, old_native=rec))

    def test_real_clock_one_callback_per_group(self):
        def generate(prompts, cap):
            return [dict(text="reply", token_count=1, stop=True, first_ns=1) for _ in prompts]

        raw = auto.acquire("old_native", generate)
        self.assertTrue(raw["passed"])
        for b in raw["batches"]:
            self.assertGreater(b["pooled"]["measured_ns"], 0)


if __name__ == "__main__":
    unittest.main()
