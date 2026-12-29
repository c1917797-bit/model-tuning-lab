"""Use the existing in-memory stream to exercise the collector's live checks."""

from contextlib import contextmanager
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import switch_rewrite_capture_cases as callbacks

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_rewrite_capture as capture
    import switch_rewrite_execution as execution
    from switch_trial import digest


class WorkerGuard(unittest.TestCase):
    def setUp(self):
        self.plan, self.raw = callbacks._sample()
        self.main = capture.capture(self.plan, self.raw, callbacks.cpu_activate)

    def test_reverting_generation_changes_at_stream_close_cannot_save_the_arm(self):
        for width in (1, 5, 8, 16):
            for fault in ("temperature", "seed_type", "cache", "release", "activation"):
                closed = []

                @contextmanager
                def active(name, spec, sid):
                    with callbacks.cpu_activate(name, spec, sid) as (proof, generate):

                        def changed(texts, options, deadline):
                            initial = dict(proof)
                            if len(texts) != width:
                                yield from generate(texts, options, deadline)
                                return
                            try:
                                if fault == "temperature":
                                    options["temperature"] = 1
                                elif fault == "seed_type":
                                    options["seed"] = False
                                elif fault == "cache":
                                    proof["prefix_cache"] = True
                                elif fault == "release":
                                    proof["released"] = True
                                else:
                                    proof["activation_sha256"] = digest("different")
                                yield from generate(texts, options, deadline)
                            finally:
                                proof.update(initial)
                                closed.append(width)
                                if fault in ("temperature", "seed_type"):
                                    options["temperature"] = options["seed"] = 0

                        yield proof, changed

                with self.subTest(width=width, fault=fault):
                    with self.assertRaises(ValueError):
                        capture.capture(
                            self.plan, self.raw, active, section="coverage", main=self.main
                        )
                    self.assertEqual(closed, [width])

    def test_live_arm_need_not_be_quiescent_until_the_stream_is_drained(self):
        @contextmanager
        def active(name, spec, sid):
            with callbacks.cpu_activate(name, spec, sid) as (proof, generate):

                def working(*args):
                    proof["quiescent"] = False
                    try:
                        yield from generate(*args)
                    finally:
                        proof["quiescent"] = True

                yield proof, working

        receipt = capture.capture(self.plan, self.raw, active, section="coverage", main=self.main)
        self.assertEqual([b["batch"] for b in receipt["batches"]], [1, 5, 8, 16])

    def test_equal_immutable_copy_is_allowed_but_signed_zero_is_not(self):
        key = next(iter(self.raw))
        options = dict(
            max_tokens=1024, temperature=0.0, seed=0, ignore_eos=False, request_sha256=(key,)
        )
        for value in ("0.0", "-0.0"):

            def copied(texts, live, deadline):
                live["temperature"] = float(value)
                self.assertIsNot(live["temperature"], options["temperature"])
                live["max_tokens"] = int("1024")
                live["request_sha256"] = tuple(list(live["request_sha256"]))
                try:
                    yield from callbacks._byte_stream(texts, live, deadline)
                finally:
                    live.update(options)

            args = (copied, (self.raw[key],), [key], self.plan["prompts"], options, 10**9)
            if value == "0.0":
                self.assertEqual(capture._group(*args)["requests"][0]["tokens"], 3)
            else:
                with self.assertRaisesRegex(ValueError, "changed live generation"):
                    capture._group(*args)

    def test_nested_profiling_does_not_pass_benchmark_but_keeps_msprof_release(self):
        name = "new_native"
        arm = self.plan["arms"][name]
        sid, settings = digest("sample"), digest("settings")
        with callbacks.cpu_activate(name, arm, sid) as (proof, _):
            proof.update(measurement_purpose="benchmark", settings_sha256=settings)
            for record in ({"profiling": True}, [{"mode": "msprof"}], ({"instrumented": True},)):
                proof["runtime"] = {"config": record}
                with self.subTest(record=record), self.assertRaises(ValueError):
                    capture._proof(proof, sid, digest(arm), False, settings, "benchmark")
            proof["measurement_purpose"] = "msprof"
            pin = capture._proof(proof, sid, digest(arm), False, settings, "msprof")
        self.assertEqual(capture._proof(proof, sid, digest(arm), True, settings, "msprof"), pin)

    def test_expired_iterator_must_not_advance(self):
        calls = []
        now = [100]
        key = next(iter(self.raw))

        def expired(texts, options, deadline):
            now[0] = deadline

            def events():
                calls.append("next")
                yield from callbacks._byte_stream(texts, options, deadline)

            return events()

        options = {k: self.plan[k] for k in capture._OPTIONS}
        with patch.object(capture.time, "perf_counter_ns", side_effect=lambda: now[0]):
            with self.assertRaises((ValueError, TimeoutError)):
                capture._group(expired, (self.raw[key],), [key], self.plan["prompts"], options, 20)
        self.assertEqual(calls, [])

    def test_reject_stale_reader_and_explicit_midstream_profiling_before_read(self):
        name = "new_native"
        key = next(iter(self.raw))
        inputs = list(self.raw[key].encode())
        expected = dict(input_tokens=len(inputs), input_ids_sha256=digest(inputs))
        pin = digest("settings")
        self.plan["preflight"] = dict(
            settings_sha256={name: pin},
            tokens=dict(new=dict(requests={key: expected}, vocab_size=256)),
        )
        for arm in self.plan["arms"].values():
            arm["execution_schema"] = execution.SCHEMA
        for fault in ("reader", "purpose", "nested", "settings", "expiry"):
            calls = []
            now = [100]

            @contextmanager
            def active(name, spec, sid):
                with callbacks.cpu_activate(name, spec, sid) as (proof, generate):

                    def read(index):
                        calls.append(index)
                        raise ValueError("unexpected call to stale reader")

                    proof.update(
                        measurement_purpose="benchmark", settings_sha256=pin, read_execution=read
                    )

                    def altered(texts, options, deadline):
                        initial = dict(proof)
                        try:
                            if fault == "reader":
                                proof["read_execution"] = lambda index: None
                            elif fault == "purpose":
                                proof["measurement_purpose"] = "msprof"
                            elif fault == "nested":
                                proof["metadata"] = {"profiling": True}
                            elif fault == "settings":
                                proof["settings_sha256"] = digest("different")
                            for event in generate(texts, options, deadline):
                                now[0] += 1
                                if "finish" in event:
                                    event["input_ids"] = inputs
                                yield event
                        finally:
                            proof.clear()
                            proof.update(initial)

                    yield proof, altered

            def hashing(obj):
                if fault == "expiry" and isinstance(obj, tuple) and len(obj) == len(inputs):
                    now[0] = 200
                return digest(obj)

            with (
                self.subTest(fault=fault),
                patch.object(capture, "digest", side_effect=hashing),
                patch.object(capture.time, "perf_counter_ns", side_effect=lambda: now[0]),
            ):
                with self.assertRaises(ValueError):
                    capture._arm(self.plan, name, [[key]], self.raw, active, set(), 100)
                self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
