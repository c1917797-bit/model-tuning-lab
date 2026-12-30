"""Online scheduling tests with local callbacks only, no sockets or service processes."""

from hashlib import sha256
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_concurrent_capture as online
    import switch_concurrent_metrics as metrics
    from switch_trial import digest


def prompts(n):
    return {
        digest(["physical", i]): f"<|im_start|>system\r\n测试 {i}  \n<|im_start|>assistant"
        for i in range(n)
    }


def completion(text, count=2):
    first = time.perf_counter_ns()
    last = first
    if count > 1:
        while last == first:
            last = time.perf_counter_ns()
    return dict(
        input_tokens=len(text.encode()),
        input_ids_sha256=digest(list(text.encode())),
        tokens=count,
        answer_sha256=digest([1, 2][:count]),
        first_ns=first,
        last_ns=last,
        finish="stop",
        cached_tokens=0,
        stream_sha256=sha256(b"data: [DONE]\n\n").hexdigest(),
    )


def collect(data, callback, width=1, **overrides):
    opts = dict(
        send=callback,
        concurrency=width,
        max_tokens=8,
        timeout_s=2,
        deadline_ns=time.perf_counter_ns() + 5_000_000_000,
    )
    opts.update(overrides)
    return online.capture(data, **opts)


class Concurrent(unittest.TestCase):
    def test_fill_one_free_lane_immediately_and_keep_physical_order(self):
        for width in (1, 5, 8, 16):
            with self.subTest(width=width):
                data = prompts(357 if width == 16 else width + 3)
                texts = list(data.values())
                seen = []
                first_wave = threading.Barrier(width, timeout=1)
                replacement = threading.Event()
                lock = threading.Lock()

                def send(text, *, max_tokens, deadline_ns, stop):
                    i = texts.index(text)
                    with lock:
                        seen.append((i, max_tokens, deadline_ns, stop))
                    if i < width:
                        first_wave.wait()
                    if i == 0 and width > 1:
                        if not replacement.wait(1):
                            raise AssertionError("collector waited for an entire batch")
                    if i == width:
                        replacement.set()
                    return completion(text)

                rows = collect(data, send, width)
                stats = metrics.summarize(rows, concurrency=width, max_tokens=8)
                self.assertEqual(stats["peak_concurrency"], width)
                self.assertEqual(sorted(i for i, *_ in seen), list(range(len(texts))))
                self.assertEqual([r["request_sha256"] for r in rows], list(data))
                self.assertEqual(sorted(i for i, *_ in seen[:width]), list(range(width)))
                self.assertEqual(len({id(t) for *_, t in seen}), 1)
                self.assertTrue(seen[0][-1].is_set())
                if width > 1:
                    self.assertLess(rows[width]["start_ns"], rows[0]["end_ns"])
                for i, limit, due, _ in seen:
                    r = rows[i]
                    self.assertEqual(
                        r.keys(),
                        completion(texts[i]).keys()
                        | {"request_sha256", "prompt_sha256", "start_ns", "end_ns"},
                    )
                    self.assertEqual(limit, 8)
                    self.assertEqual(due, r["start_ns"] + 2_000_000_000)
                    self.assertEqual(r["prompt_sha256"], sha256(texts[i].encode()).hexdigest())
                    self.assertLess(r["start_ns"], r["first_ns"])
                    self.assertLessEqual(r["last_ns"], r["end_ns"])

    def test_repeated_text_single_eos_and_original_deadline(self):
        data = dict.fromkeys(prompts(5), "same raw bytes\r\n")
        observed = []
        cutoff = time.perf_counter_ns() + 1_000_000_000

        def send(text, *, max_tokens, deadline_ns, stop):
            observed.append((text, max_tokens, deadline_ns))
            return dict(completion(text, 1), cached_tokens=None)

        rows = collect(data, send, 5, deadline_ns=cutoff, max_tokens=1)
        self.assertEqual(observed, [("same raw bytes\r\n", 1, cutoff)] * 5)
        self.assertEqual([row["request_sha256"] for row in rows], list(data))
        self.assertTrue(all(r["first_ns"] == r["last_ns"] for r in rows))

    def test_cancel_join_and_redact_after_first_failure_without_retries(self):
        data = prompts(17)
        gate = threading.Barrier(5, timeout=1)
        entered, exited = [], []

        def send(text, *, stop, **kw):
            entered.append(text)
            try:
                gate.wait()
                if text == next(iter(data.values())):
                    raise RuntimeError(text)
                if stop.wait(1):
                    exited.append(text)
                return completion(text)
            finally:
                time.sleep(0.001)

        with self.assertRaises(ValueError) as error:
            collect(data, send, 5)
        self.assertIsNone(error.exception.__context__)
        self.assertNotIn("im_start", str(error.exception))
        self.assertCountEqual(entered, list(data.values())[:5])
        self.assertCountEqual(exited, list(data.values())[1:5])

    def test_supervisor_interrupts_stalled_final_callback_and_drains(self):
        for limit in ("global", "request"):
            with self.subTest(limit=limit):
                state = []
                data = prompts(2)

                def send(text, *, stop, **kw):
                    state.append(text)
                    if text == list(data.values())[-1]:
                        state.append(stop.wait(1))
                        time.sleep(0.005)
                        state.append("drained")
                    return completion(text)

                options = (
                    dict(timeout_s=0.1)
                    if limit == "request"
                    else dict(deadline_ns=time.perf_counter_ns() + 100_000_000)
                )
                with self.assertRaises(TimeoutError):
                    collect(data, send, **options)
                self.assertEqual(state, [*data.values(), True, "drained"])

    def test_only_complete_cold_observations_can_consume_more_rows(self):
        for change in (
            dict(input_tokens=True),
            dict(input_tokens=2**31),
            dict(input_ids_sha256="bad"),
            dict(input_ids_sha256=digest([])),
            dict(tokens=True),
            dict(tokens=9),
            dict(tokens=1),
            dict(tokens=0),
            dict(finish="length"),
            dict(answer_sha256="0" * 64),
            dict(stream_sha256=None),
            dict(stream_sha256=sha256(b"").hexdigest()),
            dict(first_ns=0),
            dict(last_ns=2**63),
            dict(cached_tokens=False),
            dict(cached_tokens=1),
            dict(answer="do not retain"),
            None,
        ):
            sent = []

            def send(text, **kw):
                sent.append(text)
                return dict(completion(text), **change) if change is not None else {}

            with self.subTest(change=change), self.assertRaises(ValueError):
                collect(prompts(3), send)
            self.assertEqual(len(sent), 1)

    def test_invalid_last_prompt_or_settings_never_send(self):
        calls = []

        def send(text, **kw):
            calls.append(text)
            return completion(text)

        for opts in (
            dict(concurrency=2),
            dict(concurrency=True),
            dict(concurrency=5),
            dict(max_tokens=0),
            dict(max_tokens=True),
            dict(max_tokens=2**31),
            dict(timeout_s=float("nan")),
            dict(timeout_s=False),
            dict(deadline_ns=True),
        ):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                collect(prompts(3), send, **opts)
        for bad in ({"invalid": "x"}, {digest(7): ""}, {digest(7): "\ud800"}):
            with self.assertRaises(ValueError):
                collect({**prompts(2), **bad}, send)
        with self.assertRaises(TimeoutError):
            collect(prompts(1), send, deadline_ns=time.perf_counter_ns())
        self.assertEqual(calls, [])
