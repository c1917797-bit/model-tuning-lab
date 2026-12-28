import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import hot292
import phase295
import probe221
from test_hot292 import engine, request


def read(root):
    return [json.loads(row) for row in (root / "phase295.jsonl").read_text().splitlines()]


def instrument(root):
    cls = engine()
    trace, tags = [], []
    probe221.attach(cls, "add", trace.extend)
    hot292.policy(cls, "add", tags.append)
    original = cls._process_engine_step
    phase295.attach(cls, "add", root)
    assert cls._process_engine_step.__wrapped__ is original
    return cls, trace, tags


class Coverage(unittest.TestCase):
    def test_cold_then_tail_and_tagged_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cls, trace, tags = instrument(root)
            installed = cls.run_busy_loop
            phase295.attach(cls, "add", root)
            self.assertIs(cls.run_busy_loop, installed)
            req = ("add", (request(),))

            def work(e):
                e._single292 = False
                e.run_step(req)
                e._single292 = True
                e.run_step(*([req]*31))
                e.run_step()
                e.running = 0
                e.run_step(req, req, req)
                e.run_step()
                e.running = 0
                e.run_step(("add", (request(first=10),)))

            obj = cls()
            self.assertIsNone(obj.run_busy_loop(work))
            rows = read(root)
            self.assertEqual([(r["step"], r["adds"]) for r in rows],
                             [(1, 1), (2, 31), (4, 1), (5, 2), (6, 1)])
            self.assertEqual([(r["step"], r["adds"]) for r in rows],
                             [(r["step"], len(r["arrivals"])) for r in trace if r["arrivals"]])
            self.assertEqual([r["tagged"] for r in rows], [False, False, True, False, True])
            self.assertEqual([r["active"] for r in rows], [False, False, True, False, False])
            self.assertEqual([r["single_start"] for r in rows], [False, True, True, True, True])
            self.assertEqual([(r["step"], r["active"]) for r in rows if r["tagged"]],
                             [(r["step"], r["active"]) for r in tags])
            self.assertEqual([r["active"] for r in rows], [obj.steps[r["step"]-1][1] for r in rows])
            self.assertTrue(all(r["pid"] == os.getpid() and r["status"] == "ok" for r in rows))
            self.assertTrue(all(set(r) == {"pid", "step", "adds", "single_start", "single_end",
                                           "tagged", "active", "status"} for r in rows))
            with self.assertRaises(FileExistsError):
                cls().run_busy_loop(work)

    def test_startup_transition_and_actual_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cls, _, tags = instrument(root)
            e = cls()
            e._single292 = False
            req = ("add", (request(),))
            # The input thread starts while S221 is already waiting in native intake.
            get = e.input_queue.get
            def starting(*args, **kwargs):
                e._single292 = True
                return get(*args, **kwargs)
            e.input_queue.get = starting

            def work(e):
                e.run_step(req)
                e.running = 0
                e.input_queue.put(req)
                e._process_input_queue()
                self.assertTrue(e._event292["solo"])
                e.running = 1  # Actual engine entry can still decline hot execution.
                e._process_engine_step()

            e.run_busy_loop(work)
            cold, rejected = read(root)
            self.assertFalse(cold["single_start"])
            self.assertTrue(cold["single_end"])
            self.assertFalse(cold["tagged"])
            self.assertTrue(rejected["tagged"])
            self.assertFalse(rejected["active"])
            self.assertEqual([r["step"] for r in tags], [2])

    def test_preserve_failures_and_unexecuted_adds(self):
        for case in ("intake_error", "engine_error", "loop_exit_before_step", "next_poll_before_step"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cls, _, _ = instrument(root)

                def work(e):
                    e.input_queue.put(("add", () if case == "intake_error" else (request(),)))
                    e._process_input_queue()
                    if case == "engine_error":
                        e.fail = True
                        e._process_engine_step()
                    if case == "next_poll_before_step":
                        e._process_input_queue()

                if case.endswith("error"):
                    with self.assertRaises(IndexError if case == "intake_error" else ValueError):
                        cls().run_busy_loop(work)
                else:
                    cls().run_busy_loop(work)
                row, = read(root)
                self.assertEqual((row["step"], row["adds"], row["status"]), (1, 1, case))
                self.assertIs(row["active"], False if case == "engine_error" else None)

    def test_registration_guards(self):
        with patch.dict(os.environ, VLLM_PLUGINS="base"):
            phase295.register()
        with patch.dict(os.environ, VLLM_PLUGINS="q295_phase"):
            with self.assertRaises(RuntimeError):
                phase295.register()
        with self.assertRaises(RuntimeError):
            phase295.attach(engine(), "add", None)
        with self.assertRaises(RuntimeError):
            phase295.engine_entry(engine()._process_engine_step)


if __name__ == "__main__":
    unittest.main()
