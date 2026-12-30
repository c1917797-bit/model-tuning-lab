"""Use the pinned physical rows and short synthetic callbacks. No model or service."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_auto_workload as auto
    import switch_auto_review as review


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

    def test_round_robin_restart_exact_reassembly_and_complete_comparison(self):
        f = Generator()
        with (
            TemporaryDirectory() as folder,
            patch.object(auto, "time", SimpleNamespace(perf_counter_ns=lambda: f.tick)),
        ):
            opts = dict(binding_sha256="b" * 64)
            for width in auto.dataset.WIDTHS:
                one = auto.resume("new_native", f, folder, max_calls=1, **opts)
                self.assertEqual((one["calls"], one["status"]), (1, "partial"))
                self.assertIsNone(one["record"])
                a = one["attempts"][0]
                self.assertEqual((a["batch"], a["round"], a["group"]), (width, 0, 0))
                self.assertEqual((a["wall_ns"], a["output_tokens"]), (99_999, 2 * width))
                self.assertEqual(a["first_ns"], [49_999] * width)
                opts["expected_sha256"] = one["progress_sha256"]
            # Stop after all of Batch 16 plus part of each other schedule.
            partial = auto.resume("new_native", f, folder, max_calls=364, **opts)
            self.assertEqual([x["completed_groups"] for x in partial["batches"]], [92] * 4)
            self.assertTrue(partial["batches"][-1]["complete"])
            self.assertEqual(partial["attempts"][-1]["section"], "coverage")
            self.assertIsNone(partial["record"])
            with self.assertRaises(ValueError):
                auto.compare(dict(self.data, new_native=partial))
            opts["expected_sha256"] = partial["progress_sha256"]
            final = auto.resume("new_native", f, folder, **opts)
            self.assertEqual((final["calls"], final["status"]), (1988 - 368, "complete"))
            self.assertEqual(final["record"], self.data["new_native"])
            self.assertTrue(auto.compare(dict(self.data, new_native=final["record"]))["passed"])
            self.assertEqual(sum(f.widths.values()), 1988)
            for w in auto.dataset.WIDTHS:
                self.assertEqual(
                    [a for a in f.inputs if len(a) == w],
                    [a for a in self.control.inputs if len(a) == w],
                )
            checked = auto.resume("new_native", None, folder, binding_sha256="b" * 64, max_calls=0)
            self.assertEqual(checked["record"], final["record"])
            self.assertEqual(checked["progress_sha256"], final["progress_sha256"])
            self.assertEqual(checked["calls"], 0)

    def test_review_splits_only_groups_with_a_first_token_for_every_slot(self):
        f = Generator(mode="empty")

        def staggered(prompts, cap):
            rows = f(prompts, cap)
            rows[-1]["first_ns"] += 1
            return rows

        with (
            TemporaryDirectory() as folder,
            patch.object(auto, "time", SimpleNamespace(perf_counter_ns=lambda: f.tick)),
        ):
            step = auto.resume(
                "new_native", staggered, folder, max_calls=5, binding_sha256="b" * 64
            )
            report = review.batch_progress(folder, expect=step["progress_sha256"])
            one, five, eight, _ = [b["sections"]["warmup_primary"] for b in report["batches"]]
            self.assertEqual((one["groups_with_first"], one["all_first_ns"]), (2, 100000))
            self.assertEqual(five["post_first_ns"], 49999)
            self.assertAlmostEqual(five["post_first_share"], 49999 / 99999)
            self.assertEqual((eight["wall_ns"], eight["observed_wall_ns"]), (99999, 0))
            self.assertIsNone(eight["post_first_share"])

            # The summary walks the files after validating all measurements.
            # A concurrent replacement of a middle file can leave the tail intact.
            read = auto._read
            visited = []

            def replace_during_summary(path):
                body, pin = read(path)
                if path.name == "00000002.json":
                    visited.append(path)
                    if len(visited) == 2:
                        body["measurement"]["wall_ns"] += 1
                        pin = auto.digest(body)
                return body, pin

            with patch.object(auto, "_read", side_effect=replace_during_summary):
                with self.assertRaisesRegex(ValueError, "prefix changed"):
                    review.batch_progress(folder, expect=step["progress_sha256"])

    def test_failure_isolated_and_retried_without_advancing_failed_slots(self):
        f = Generator()

        def faulty(prompts, cap):
            if len(prompts) == 5:
                raise MemoryError("private-message")
            if len(prompts) == 8:
                return []
            return f(prompts, cap)

        with (
            TemporaryDirectory() as folder,
            patch.object(auto, "time", SimpleNamespace(perf_counter_ns=lambda: f.tick)),
        ):
            opts = dict(binding_sha256="c" * 64)
            first = auto.resume("old_native", faulty, folder, max_calls=6, **opts)
            self.assertIsNone(first["record"])
            self.assertEqual(first["status"], "blocked")
            self.assertEqual([a["batch"] for a in first["attempts"]], [1, 5, 8, 16, 1, 16])
            self.assertEqual(
                [a["error_type"] for a in first["batches"]],
                [None, "MemoryError", "ValueError", None],
            )
            self.assertEqual([a["completed_groups"] for a in first["batches"]], [2, 0, 0, 2])
            for path in Path(folder).iterdir():
                data = path.read_text(encoding="utf-8")
                for text in ("private-message", "private-output-only", "<|im_start|>"):
                    self.assertNotIn(text, data)
            step = auto.resume("old_native", f, folder, max_calls=2, widths=[8, 5], **opts)
            self.assertEqual(step["status"], "partial")
            self.assertEqual([a["batch"] for a in step["attempts"]], [5, 8])
            for bad, good in zip(first["attempts"][1:3], step["attempts"]):
                self.assertIsNone(bad["wall_ns"])
                self.assertEqual(bad["keys_sha256"], good["keys_sha256"])
            self.assertEqual([a["completed_groups"] for a in step["batches"]], [2, 1, 1, 2])

    def test_interruption_keeps_last_committed_group_without_partial_publication(self):
        f = Generator()
        with (
            TemporaryDirectory() as folder,
            patch.object(auto, "time", SimpleNamespace(perf_counter_ns=lambda: f.tick)),
        ):
            opts = dict(binding_sha256="d" * 64, max_calls=2)

            def interrupted(prompts, cap):
                if len(prompts) == 5:
                    raise KeyboardInterrupt
                return f(prompts, cap)

            with self.assertRaises(KeyboardInterrupt):
                auto.resume("new_optimized", interrupted, folder, **opts)
            Path(folder, ".pending-incomplete").write_bytes(b"{")
            with patch.object(auto.os, "fsync", side_effect=OSError("write failed")):
                with self.assertRaises(OSError):
                    auto.resume("new_optimized", f, folder, **opts)
            self.assertFalse(Path(folder, "00000002.json").exists())
            result = auto.resume("new_optimized", f, folder, **opts)
            self.assertEqual([a["batch"] for a in result["attempts"]], [5, 8])
            self.assertEqual([a["completed_groups"] for a in result["batches"]], [1, 1, 1, 0])

    def test_pin_binding_shape_and_index_gaps_rejected_before_callback(self):
        f = Generator()
        with (
            TemporaryDirectory() as folder,
            patch.object(auto, "time", SimpleNamespace(perf_counter_ns=lambda: f.tick)),
        ):
            opts = dict(arm="new_native", binding_sha256="b" * 64, max_calls=3, folder=folder)
            initial = auto.resume(generate=f, **opts)
            for change in (
                dict(arm="old_native"),
                dict(binding_sha256="c" * 64),
                dict(max_tokens=511),
                dict(expected_sha256="a" * 64),
                dict(max_calls=True),
                dict(max_calls=-1),
                dict(widths=[True]),
                dict(widths=[5, 5]),
                dict(widths=[3]),
                dict(widths=[]),
            ):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    auto.resume(generate=f, **dict(opts, **change))
            path = Path(folder, "00000002.json")
            original = path.read_bytes()
            path.unlink()
            with self.assertRaises(ValueError):
                auto.resume(generate=f, **opts)
            for bad in ("measurement", "slot", "previous", "repeat", "checksum", "duplicate"):
                data = json.loads(original)
                data.pop("sha256")
                if bad == "measurement":
                    data["measurement"]["rows"].pop()
                elif bad == "slot":
                    data["keys_sha256"] = "e" * 64
                elif bad == "previous":
                    data["previous_sha256"] = "1" * 64
                elif bad == "repeat":
                    data["round"] += 1
                data["sha256"] = auto.digest(data) if bad != "checksum" else "2" * 64
                public = json.dumps(data)
                if bad == "duplicate":
                    public = '{"round":0,' + public[1:]
                path.write_text(public, encoding="utf-8")
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    auto.resume(generate=f, **opts)
            path.write_bytes(original)
            Path(folder, "00000003.json").unlink()
            with self.assertRaises(ValueError):
                auto.resume(generate=f, **opts, expected_sha256=initial["progress_sha256"])
            self.assertEqual(sum(f.widths.values()), 3)


if __name__ == "__main__":
    unittest.main()
