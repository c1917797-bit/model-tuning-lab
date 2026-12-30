"""Memory-only synchronous API tests. No vLLM imports, workers or performance receipt."""

from hashlib import sha256
from pathlib import Path
import sys
import time
from types import SimpleNamespace as Record
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_rewrite_capture as capture
    import switch_rewrite_vllm as adapter
    from switch_trial import digest


SID = digest("test sample")
TEXTS = ("<|im_start|>user\n 日志\r\n<|im_end|>",) * 2
KEYS = (digest("row 1"), digest("row 2"))
OPTIONS = dict(request_sha256=KEYS, max_tokens=4, temperature=0, seed=0, ignore_eos=False)


def sampling(**kw):
    return Record(output_kind=Record(name="CUMULATIVE"), stop=[], **kw)


class LocalEngine:
    def __init__(self, fault=None):
        self.pending = {}
        self.added = []
        self.aborted = []
        self.steps = 0
        self.fault = fault

    def has_unfinished_requests(self):
        if self.fault == "slow_busy" and self.pending:
            self.clock = 100
        return bool(self.pending)

    def add_request(self, rid, prompt, params):
        assert prompt.keys() == {"prompt_token_ids"}
        self.pending[rid] = (prompt["prompt_token_ids"], params)
        self.added.append(rid)
        if self.fault == "partial":
            raise RuntimeError("registered but failed")

    def step(self):
        self.steps += 1
        fault = self.fault
        if fault == "raise":
            raise RuntimeError("step failed")
        if fault == "empty" and self.steps == 1:
            return []
        done = self.steps == (3 if fault == "empty" else 2)
        rows = []
        for rid in reversed(list(self.pending)):
            ids, params = self.pending[rid]
            tokens = [43, 2] if done else [43]
            if fault == "mutated":
                params.ignore_eos = True
            if fault == "buffer":
                tokens = [43, 44]
            if fault == "rewrite" and done:
                tokens[0] = 51
            if fault == "bad_stop" and done:
                tokens[-1] = 8
            reason = "stop" if done else None
            if fault == "length" and done:
                tokens[-1] = 44
                reason = "length"
            out = Record(index=0, token_ids=tokens, text="ok", finish_reason=reason)
            rows.append(
                Record(
                    request_id="other" if fault == "foreign" else rid,
                    prompt_token_ids=ids + [5] if fault == "prompt" else ids,
                    num_cached_tokens=1 if fault == "cache" else 0,
                    finished=done,
                    outputs=[out],
                )
            )
            if done:
                del self.pending[rid]
        if fault == "duplicate":
            return [rows[0], rows[0]]
        return rows

    def abort_request(self, rid):
        self.aborted.append(rid)
        self.pending.pop(rid, None)
        if self.fault == "abort" and len(self.aborted) == 1:
            raise RuntimeError("cancel failed")


class VllmAdapter(unittest.TestCase):
    def make(self, fault=None, factory=sampling):
        self.engine = LocalEngine(fault)
        self.encoding = []

        def encode(text, *, add_special_tokens):
            self.encoding.append((text, add_special_tokens))
            return Record(ids=list(text.encode()))

        return adapter.bind(self.engine, factory, encode=encode, sample_sha256=SID, stop_ids=[2])

    def stream(self, fault=None, **kw):
        return self.make(fault)(TEXTS, dict(OPTIONS, **kw), time.perf_counter_ns() + 10**9)

    def test_submit_all_before_first_step_and_emit_live_tokens(self):
        stream = self.stream()
        self.assertEqual(next(stream), dict(index=1, token_id=43))
        e = self.engine
        self.assertEqual(e.steps, 1)
        self.assertEqual(self.encoding, [(text, False) for text in TEXTS])
        self.assertEqual([rid.split(":")[-1] for rid in e.added], list(KEYS))
        self.assertTrue(all(rid.startswith(SID + ":") for rid in e.added))
        self.assertEqual(next(stream), dict(index=0, token_id=43))
        self.assertEqual(e.steps, 1)
        endings = [event for event in stream if "finish" in event]
        self.assertEqual([r["index"] for r in endings], [1, 0])
        self.assertTrue(all(r["finish"] == "stop" for r in endings))
        self.assertFalse(e.aborted or e.pending)

    def test_collector_checks_actual_ids_and_allows_progress_only_steps(self):
        ids = list(TEXTS[0].encode())
        refs = {k: dict(input_tokens=len(ids), input_ids_sha256=digest(ids)) for k in KEYS}
        result = capture._group(
            self.make("empty"),
            TEXTS,
            KEYS,
            {k: sha256(bytes(ids)).hexdigest() for k in KEYS},
            OPTIONS,
            10**9,
            encoding=dict(requests=refs, vocab_size=256),
        )
        self.assertEqual(self.engine.steps, 3)
        for row in result["requests"]:
            self.assertEqual(row["input_ids_sha256"], digest(ids))
            self.assertEqual(row["answer_sha256"], digest([43, 2]))
            self.assertEqual(len(row["visible_ns"]), 2)

    def test_length_is_not_reported_as_natural_stop(self):
        ends = [r for r in self.stream("length", max_tokens=2) if "finish" in r]
        self.assertEqual([r["finish"] for r in ends], ["length", "length"])

    def test_bad_sampler_or_duplicate_request_rejected_before_submission(self):
        for change in (
            dict(seed=42),
            dict(output_kind="FINAL_ONLY"),
            dict(stop=["x"]),
            dict(stop_token_ids=[8]),
            dict(ignore_eos=True),
            dict(n=2),
        ):

            def invalid(**kw):
                result = sampling(**kw)
                vars(result).update(change)
                return result

            stream = self.make(factory=invalid)(TEXTS, OPTIONS, time.perf_counter_ns() + 10**9)
            with self.assertRaises(ValueError):
                next(stream)
            self.assertFalse(self.engine.added)
        with self.assertRaises(ValueError):
            next(self.stream(request_sha256=(KEYS[0], KEYS[0])))
        self.assertFalse(self.engine.added)

    def test_failures_cancel_only_our_requests(self):
        for fault in (
            "partial",
            "raise",
            "mutated",
            "cache",
            "prompt",
            "foreign",
            "duplicate",
            "buffer",
            "rewrite",
            "bad_stop",
        ):
            with self.subTest(fault=fault):
                with self.assertRaises((ValueError, RuntimeError)):
                    list(self.stream(fault))
                self.assertEqual(self.engine.added, self.engine.aborted)
                self.assertNotIn("other", self.engine.aborted)

    def test_exclusivity_close_deadline_and_failed_cancellation(self):
        stream = self.stream()
        self.engine.pending["other"] = None
        with self.assertRaises(ValueError):
            next(stream)
        self.assertFalse(self.engine.aborted or self.engine.added)
        for fault in (None, "abort", "timeout"):
            stream = self.stream(fault)
            next(stream)
            if fault == "abort":
                with self.assertRaisesRegex(ValueError, "cancellation failed"):
                    stream.close()
            elif fault == "timeout":
                with patch.object(adapter.time, "perf_counter_ns", return_value=2**63):
                    with self.assertRaises(TimeoutError):
                        next(stream)
            else:
                stream.close()
            self.assertEqual(self.engine.aborted, self.engine.added)

    def test_deadline_rechecked_before_stepping(self):
        generate = self.make("slow_busy")
        self.engine.clock = 0
        with patch.object(adapter.time, "perf_counter_ns", side_effect=lambda: self.engine.clock):
            with self.assertRaises(TimeoutError):
                next(generate(TEXTS, OPTIONS, 100))
        self.assertEqual(self.engine.steps, 0)
        self.assertEqual(len(self.engine.aborted), 2)


if __name__ == "__main__":
    unittest.main()
