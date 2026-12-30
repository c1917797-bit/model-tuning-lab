"""Cumulative output from a local byte tokenizer and synchronous fixture only."""

from contextlib import contextmanager
from copy import deepcopy
import unittest

import switch_cycle_quality_cases as fx

cycle = fx.cycle


class Cumulative(fx.Sync):
    """Interleave a stop at step two and a cap at step three in reverse slot order."""

    def step(self):
        self.steps += 1
        rows = []
        for rid in reversed(list(self.pending)):
            ids, params = self.pending[rid]
            first = b"first" in bytes(ids)
            tokens = [65 if first else 66]
            reason = None
            if self.steps > 1:
                tokens.extend([67, 68, 2] if first else [69])
                if first:
                    reason = "stop"
                elif self.steps == 3:
                    tokens.extend([70, 71])
                    reason = "length"
                if self.fault == "prefix":
                    tokens[0] = 90
                if self.fault == "internal_eos":
                    tokens[1] = 2
                if self.fault == "truncated":
                    reason = "length"
                if self.fault == "stop":
                    reason = "stop"
                if self.fault == "sampling":
                    params.ignore_eos = True
            out = fx.wire.Record(
                index=0, token_ids=tokens, text=bytes(tokens).decode(), finish_reason=reason
            )
            rows.append(
                fx.wire.Record(
                    request_id=rid if self.fault != "foreign" else "unexpected",
                    prompt_token_ids=ids + [3] if self.fault == "prompt" else ids,
                    num_cached_tokens=int(self.fault == "cache"),
                    outputs=[out],
                    finished=reason is not None,
                )
            )
            if reason:
                del self.pending[rid]
        if self.fault == "duplicate":
            rows.append(rows[0])
        return rows


class StringStop(fx.Sync):
    """The native stop sequence crosses several cumulative outputs."""

    def step(self):
        sizes = [1, 4, 7, 9]
        size = sizes[self.steps]
        self.steps += 1
        done = size == sizes[-1]
        result = []
        for rid, (ids, params) in list(self.pending.items()):
            assert params.stop == ["Question"] and not params.include_stop_str_in_output
            tokens = list(b"7Question"[:size])
            if self.fault == "prefix" and size > 1:
                tokens[0] = 56
            out = fx.wire.Record(
                index=0,
                token_ids=tokens,
                text="7" if done else "",
                finish_reason="stop" if done else None,
                stop_reason="Question" if done else None,
            )
            result.append(
                fx.wire.Record(
                    request_id=rid,
                    prompt_token_ids=ids,
                    num_cached_tokens=0,
                    outputs=[out],
                    finished=done,
                )
            )
            if done:
                del self.pending[rid]
        return result


class QualityStream(unittest.TestCase):
    def setUp(self):
        self.audits = []
        self.engine = Cumulative()

    def run_batch(self, *, mtp=2, ds="longbenchv2", audit=None):
        def persist(raw):
            self.audits.append(deepcopy(raw))
            return fx.digest(raw)

        @contextmanager
        def factory(name, arm, binding):
            active = dict(binding, service_sha256=fx.digest("fixture"))
            yield active, self.engine, self.engine.sampling, self.engine, [2]

        generation = cycle.quality.generation()
        generation.update(max_output_tokens=16 if ds == "gsm8k" else 4, raw_prompts=["humaneval"])
        generation["stop"]["humaneval"] = []
        activate = cycle.bind(factory, audit=audit or persist, timeout_s=2)
        with activate("new_optimized", {}, dict(mtp=mtp)) as (_, generate):
            return generate(ds, 1, ("first", "second"), generation)

    def test_interleaved_cumulative_stops_caps_and_private_input_order(self):
        for ds in ("longbenchv2", "humaneval", "business"):
            result = self.run_batch(ds=ds)
            original = self.audits[-1]
            self.assertEqual(result["run_sha256"], fx.digest(original))
            self.assertEqual(original["output_ids"], [[65, 67, 68, 2], [66, 69, 70, 71]])
            self.assertEqual(original["output_increments"], [[1, 3], [1, 1, 2]])
            rows = result["rows"]
            self.assertEqual([r["finish_reason"] for r in rows], ["stop", "length"])
            self.assertEqual([r["response_text"] for r in rows], ["ACD", "BEFG"])
            self.assertEqual([r["output_tokens"] for r in rows], [4, 4])
            prompt = b"first" if ds == "humaneval" else b"user first assistant"
            self.assertEqual(bytes(rows[0]["input_ids"]), prompt)
            self.assertFalse(self.engine.pending or self.engine.aborted)

    def test_no_multi_token_permission_from_sampler_or_unreviewed_width(self):
        for width in (0, 1, True, -1):
            with self.subTest(width=width), self.assertRaises(ValueError):
                self.run_batch(mtp=width)
            self.assertFalse(self.audits or self.engine.pending)

    def test_native_string_stop_spans_increments_and_cannot_rewrite_prefix(self):
        self.engine = StringStop()
        result = self.run_batch(ds="gsm8k")
        self.assertEqual(self.audits[-1]["output_increments"], [[1, 3, 3, 2]] * 2)
        self.assertEqual(self.audits[-1]["output_ids"], [list(b"7Question")] * 2)
        self.assertEqual([r["response_text"] for r in result["rows"]], ["7", "7"])
        self.engine = StringStop("prefix")
        with self.assertRaisesRegex(ValueError, "cumulative"):
            self.run_batch(ds="gsm8k")
        self.engine = StringStop()
        with self.assertRaisesRegex(ValueError, "cumulative"):
            self.run_batch(ds="gsm8k", mtp=1)
        self.assertEqual(len(self.audits), 1)
        self.assertTrue(self.engine.aborted)

    def test_cancel_on_rewrite_early_stop_duplicate_or_drift_without_audit(self):
        for fault in (
            "prefix",
            "internal_eos",
            "truncated",
            "stop",
            "sampling",
            "cache",
            "prompt",
            "duplicate",
            "foreign",
        ):
            self.engine = Cumulative(fault)
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.run_batch()
            self.assertTrue(self.engine.aborted)
            self.assertFalse(self.engine.pending or self.audits)

    def test_mutated_private_increment_log_invalidates_whole_run(self):
        def corrupt(raw):
            pin = fx.digest(raw)
            raw["output_increments"][0] = [4]
            return pin

        with self.assertRaisesRegex(ValueError, "original"):
            self.run_batch(audit=corrupt)
