import json
import os
from pathlib import Path
from queue import Queue
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import direct288
import hot292 as h
import probe221
import probe287
import tail289
from test_probe287 import EngineCoreRequest, MsgpackDecoder, zmq  # Receiver's private globals.


def request(first=7, length=5, **kwargs):
    return SimpleNamespace(num_prompt_tokens=length, prompt_token_ids=[first] + [4]*(length-1),
                           **kwargs)


def engine():
    class Engine:
        def __init__(self):
            self.input_queue = Queue()
            self.aborts_queue = Queue()
            self.running = 0
            self.waiting = 0
            self.events = []
            self.steps = []
            self._single292 = self.process_input_queue_block = True
            self.scheduler = SimpleNamespace(cache_config=SimpleNamespace(
                block_size=4, enable_prefix_caching=True),
                get_request_counts=lambda: (self.running, self.waiting))

        def is_running(self):
            return True

        def has_work(self):
            return bool(self.running + self.waiting)

        def _notify_idle_state_callbacks(self):
            pass

        def _handle_client_request(self, kind, value):
            self.events.append((kind, value))
            if kind == "add":
                self.waiting += 1

        def _process_input_queue(self):
            while not self.input_queue.empty():
                self._handle_client_request(*self.input_queue.get_nowait())

        def _process_engine_step(self):
            self.steps.append((self.waiting, getattr(self, "_active289", False)))
            if getattr(self, "fail", False):
                raise ValueError("device error")
            self.running += self.waiting
            self.waiting = 0

        def run_busy_loop(self, callback):
            callback(self)

        def process_input_sockets(self, addresses, coord, identity, ready):
            return self._single292

        def run_step(self, *rows):
            for row in rows:
                self.input_queue.put(row)
            self._process_input_queue()
            self._process_engine_step()

    return Engine


class Hot(unittest.TestCase):
    def test_s221_alignment_and_no_extra_tail_delay(self):
        events, trace = [], []
        cls = engine()
        probe221.attach(cls, "add", trace.extend)
        h.policy(cls, "add", events.append)
        old = cls._process_input_queue
        h.policy(cls, "add", events.append)
        self.assertIs(cls._process_input_queue, old)
        a = ("add", (request(),))
        b = ("add", (request(first=10),))

        def run(e):
            e.run_step(b, a)
            e.running = 0
            e.run_step(a, a, b)
            self.assertEqual(e.input_queue.qsize(), 2)
            e.run_step()
            e.run_step(a)
            e.running = 0
            e.run_step(a)
            self.assertEqual(e.steps, [(2, False), (1, True), (2, False), (1, False), (1, True)])
            self.assertEqual(e.events, [b, a, a, a, b, a, a])
            self.assertFalse(e._active289)

        cls().run_busy_loop(run)
        self.assertEqual([x["step"] for x in events], [1, 2, 5])
        self.assertEqual([x["queued"] for x in events], [1, 2, 0])
        self.assertEqual([x["seen"] for x in events], [False, True, True])
        self.assertEqual([len(x["arrivals"]) for x in trace], [2, 1, 2, 1, 1])
        self.assertEqual(set(events[1]), {"pid", "step", "block", "source", "eligible", "seen",
                                          "solo", "aborted", "queued", "active"})
        self.assertEqual(events[1]["source"], "tokens")
        for r in trace:
            self.assertTrue(all(r["begin"] <= got <= r["end"] for put, got in r["arrivals"]))

    def test_control_abort_exception_and_disabled(self):
        logs = []
        cls = engine()
        h.policy(cls, "add", logs.append)
        e = cls()
        a = ("add", (request(),))
        ctrl = ("utility", None)
        e.run_step(a)
        e.running = 0
        e.run_step(a, a, ctrl)
        self.assertTrue(logs[-1]["aborted"])
        self.assertEqual(e.events[-3:], [a, a, ctrl])
        e.running = 0
        e.aborts_queue.put("pending")
        e.run_step(a, a)
        self.assertTrue(logs[-1]["aborted"])
        e.aborts_queue.get_nowait()
        e.running = 0
        e.run_step(ctrl, a, a)
        self.assertEqual(e.events[-3:], [ctrl, a, a])
        self.assertFalse(any(flag for count, flag in e.steps))
        e.running = 0
        e.scheduler.cache_config.enable_prefix_caching = False
        e.run_step(a, a)
        self.assertFalse(logs[-1]["eligible"])
        e.scheduler.cache_config.enable_prefix_caching = True
        e.running = 0
        e.fail = True
        with self.assertRaisesRegex(ValueError, "device"):
            e.run_step(a)
        self.assertTrue(logs[-1]["active"])
        self.assertFalse(e._active289)

    def test_lengths_hash_and_instance_isolation(self):
        cls = engine()
        left, right = cls(), cls()
        self.assertEqual(h.block_width(left), 4)
        for n in (1, 4, 9, 15):
            self.assertIsNone(h.prefix(request(length=n), 4))
        for key in ("prompt_embeds", "lora_request", "mm_features", "cache_salt", "resumable"):
            self.assertIsNone(h.prefix(request(**{key: True}), 4))
        r = request(block_hashes=[b"opaque-key"])
        first = h.observe(left, r)
        self.assertEqual(first["source"], "block_hash")
        self.assertFalse(first["seen"])
        self.assertTrue(h.observe(left, r)["seen"])
        self.assertFalse(h.observe(right, r)["seen"])
        self.assertNotIn("opaque-key", json.dumps(first))
        for j in range(300):
            h.observe(left, request(first=j))
        self.assertLessEqual(len(left._recent292), 256)
        self.assertFalse(h.observe(left, r)["seen"])

    def test_socket_scope_and_registration(self):
        with tempfile.TemporaryDirectory() as tmp:
            cls = engine()
            h.attach(cls, Path(tmp), "add", tail289, direct288, probe287)
            h.attach(cls, Path(tmp), "add", tail289, direct288, probe287)
            self.assertFalse(hasattr(cls._process_engine_step, "_phase289"))
            e = cls()
            e._single292 = False
            self.assertFalse(e.process_input_sockets(["x"], "coord", b"id", None))
            self.assertFalse(e.process_input_sockets(["x", "y"], None, b"id", None))
            self.assertEqual(list(Path(tmp).iterdir()), [])
            self.assertTrue(e.process_input_sockets(["x"], None, b"id", None))
            self.assertFalse(e._single292)
            self.assertEqual((Path(tmp) / "tail.bin").read_bytes(), bytes(tail289.ROW.size))
        with patch.dict(os.environ, VLLM_PLUGINS="q292_hot,q226_probe"):
            with patch.object(h, "version", return_value="0.29.0"):
                with self.assertRaises(RuntimeError):
                    h.register()
        with patch.dict(os.environ, VLLM_PLUGINS="q292_hot,q226_probe,q289_tail"):
            with self.assertRaises(RuntimeError):
                h.register()


if __name__ == "__main__":
    unittest.main()
