"""Replay only artificial client clocks. No endpoint, host or device is used."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    from switch_concurrent_metrics import compare, summarize
    from switch_trial import digest


MS = 10**6


def _rows(n=4, width=2, duration=10 * MS, tokens=4):
    rows = []
    for i in range(n):
        start = (i // width) * duration
        rows.append(
            dict(
                request_sha256=digest(["row", i]),
                prompt_sha256=digest("repeated prompt"),
                input_ids_sha256=digest([1, 2]),
                input_tokens=2,
                answer_sha256=digest(list(range(tokens))),
                tokens=tokens,
                start_ns=start,
                first_ns=start + 2 * MS,
                last_ns=start + (2 if tokens == 1 else 8) * MS,
                end_ns=start + duration,
                cached_tokens=None if i % 2 else 0,
                finish="stop",
                stream_sha256=sha256(b"example SSE bytes").hexdigest(),
            )
        )
    return rows


def _run(*, width=2, limit=8, **kw):
    return summarize(_rows(width=width, **kw), concurrency=width, max_tokens=limit)


class Stops(unittest.TestCase):
    def test_replay_needs_the_emitted_terminal_id(self):
        rows = [dict(row, stop_id=3) for row in _rows()]
        settings = dict(concurrency=2, max_tokens=8, stop_ids=[1, 3])
        self.assertEqual(summarize(rows, **settings), _run())
        for bad in (True, 1.0, None, 2):
            with self.assertRaises(ValueError):
                summarize([dict(rows[0], stop_id=bad), *rows[1:]], **settings)
        with self.assertRaises(ValueError):
            summarize(_rows(), **settings)


class ConcurrentMetrics(unittest.TestCase):
    def test_wall_includes_idle_time_and_each_request_uses_its_own_start(self):
        rows = _rows()
        for row in rows[2:]:
            for key in ("start_ns", "first_ns", "last_ns", "end_ns"):
                row[key] += 5 * MS
        rows[0]["first_ns"] = MS
        out = summarize(rows[::-1], concurrency=2, max_tokens=8)
        self.assertEqual(out["measured_ns"], 25 * MS)
        self.assertEqual(out["requests_per_s"], 160)
        self.assertEqual(out["tokens_per_s"], 640)
        self.assertEqual(out["ttft_ms"]["p50"], 2)
        self.assertEqual(out["e2e_ms"]["p95"], 10)
        self.assertEqual(out["tpot_ms"]["p95"], 7 / 3)
        self.assertEqual(out["wire_counts"], dict(uncached=2, unreported=2))

    def test_exact_width_warmup_and_half_open_peak(self):
        self.assertEqual(_run(n=2)["peak_concurrency"], 2)
        self.assertEqual(_run(n=4)["peak_concurrency"], 2)
        for width in (1, 3, 5, True, 2.0):
            with self.subTest(width=width), self.assertRaises(ValueError):
                summarize(_rows(), concurrency=width, max_tokens=8)
        for limit in (0, 3, True, 2**31):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                _run(limit=limit)

    def test_reject_duplicates_incomplete_pins_nonstop_hits_and_impossible_clocks(self):
        for change in (
            dict(request_sha256=digest(["row", 1])),
            dict(extra=True),
            dict(prompt_sha256="bad"),
            dict(input_ids_sha256=digest([])),
            dict(answer_sha256=digest([])),
            dict(stream_sha256="0" * 64),
            dict(stream_sha256=sha256(b"").hexdigest()),
            dict(input_tokens=True),
            dict(tokens=0),
            dict(tokens=1),
            dict(start_ns=-1),
            dict(first_ns=0),
            dict(first_ns=8 * MS),
            dict(last_ns=1),
            dict(end_ns=7 * MS),
            dict(end_ns=2**63),
            dict(finish="length"),
            dict(cached_tokens=1),
            dict(cached_tokens=False),
        ):
            rows = _rows()
            rows[0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize(rows, concurrency=2, max_tokens=8)
        rows = _rows()
        del rows[0]["stream_sha256"]
        with self.assertRaises(ValueError):
            summarize(rows, concurrency=2, max_tokens=8)

    def test_single_token_is_not_an_interval_or_a_cross_tokenizer_regression(self):
        one = _run(tokens=1)
        self.assertEqual(one["tpot_ms"]["n"], 0)
        self.assertIsNone(one["tpot_ms"]["p95"])
        rows = _rows()
        rows[0] = _rows(tokens=1)[0]
        mixed = summarize(rows, concurrency=2, max_tokens=8)
        self.assertEqual(mixed["tpot_ms"]["n"], 3)
        same = compare([mixed] * 3, [one] * 3, same_tokenizer=True)
        self.assertFalse(same["passed"])
        self.assertIn("candidate.unavailable.tpot_p95_ms", same["reasons"])
        other = compare([mixed] * 3, [one] * 3, same_tokenizer=False)
        self.assertTrue(other["passed"])
        for key in ("tokens_per_s", "tpot_p95_ms"):
            self.assertIsNone(other["candidate_over_control"][key])
        self.assertIsNone(other["pooled"]["tokens_per_s"])
        self.assertIsNone(other["pooled_latency"]["tpot_p95_ms"])
        self.assertNotIn("samples_ns", json.dumps(other, allow_nan=False))

    def test_stability_exact_boundary_and_pooled_work_reversal(self):
        base = _run()
        slow = _run(duration=11 * MS)
        report = compare([base] * 3, [base, base, slow], same_tokenizer=True)
        self.assertEqual(report["candidate_over_control"]["requests_per_s"], 1)
        arm = report["arms"]["candidate"]
        self.assertEqual(arm["peak_concurrency"], 2)
        self.assertEqual(arm["requests"], 12)
        self.assertEqual(arm["pooled_rates"]["requests_per_s"], 12 * 10**9 / (62 * MS))
        self.assertIn("pooled_regression.requests_per_s", report["reasons"])
        self.assertNotIn("candidate.unstable.requests_per_s", report["reasons"])
        slow = _run(duration=11 * MS + 1)
        unstable = compare([base] * 3, [base, base, slow], same_tokenizer=False)
        self.assertIn("candidate.unstable.requests_per_s", unstable["reasons"])
        self.assertIn("candidate.unstable.e2e_p95_ms", unstable["reasons"])
        self.assertNotIn("candidate.unstable.tokens_per_s", unstable["reasons"])

    def test_pool_actual_requests_not_round_percentiles(self):
        base = _run(n=20)
        candidates = []
        for count in (1, 1, 2):
            rows = _rows(n=20)
            for row in rows[:count]:
                row["first_ns"] += MS // 10
            candidates.append(summarize(rows, concurrency=2, max_tokens=8))
        report = compare([base] * 3, candidates, same_tokenizer=True)
        self.assertEqual(report["candidate_over_control"]["ttft_p95_ms"], 1)
        self.assertEqual(report["arms"]["candidate"]["ttft_ms"]["p95"], 2.1)
        self.assertEqual(report["pooled_latency"]["ttft_p95_ms"]["treatment_count"], 60)
        self.assertEqual(report["reasons"], ["pooled_regression.ttft_p95_ms"])

    def test_one_clock_tick_regression_survives_float_rounding(self):
        base = _run(n=2, duration=2**62)
        slow = _run(n=2, duration=2**62 + 1)
        report = compare([base] * 4, [slow] * 4, same_tokenizer=True)
        self.assertFalse(report["passed"])
        self.assertIn("regression.requests_per_s", report["reasons"])
        self.assertIn("regression.e2e_p95_ms", report["reasons"])

    def test_token_cap_and_paired_summary_drift(self):
        capped = _run(limit=4)
        out = compare([capped] * 3, [capped] * 3, same_tokenizer=True)
        self.assertIn("control.at_limit", out["reasons"])
        self.assertIn("candidate.at_limit", out["reasons"])
        base = _run()
        self.assertTrue(compare([base] * 10, [base] * 10, same_tokenizer=True)["passed"])
        changed = deepcopy(base)
        changed["ttft_ms"]["p95"] = 0
        for bad in (changed, capped, _run(width=1), _run(n=5)):
            with self.assertRaises(ValueError):
                compare([base] * 3, [base, bad, base], same_tokenizer=True)
        for n, m, same in ((3, 4, True), (2, 2, True), (11, 11, True), (3, 3, 1)):
            with self.assertRaises(ValueError):
                compare([base] * n, [base] * m, same_tokenizer=same)
