"""Queue transition cases for in-process, chunked pipeline execution. No engine import."""

from collections import deque
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest

import switch_ascend_replica_probe_cases as fx

pipe = fx.host.launch.pipeline


class Queue(unittest.TestCase):
    def setUp(self):
        self.queue = deque(maxlen=2)
        self.core = NS(batch_queue=self.queue, batch_queue_size=2)
        self.front = NS(engine_core=NS(engine_core=self.core))
        self.prompt = (None, fx.fx.schedule({"req": [7, 8]}, True), None)
        self.decode = (None, fx.fx.schedule({"req": [7, 8]}, False), None)
        self.empty = (None, fx.fx.schedule({}, False), None)

    def advance(self, add=None, take=False, values=()):
        def step():
            if add:
                self.queue.appendleft(add)
            if take:
                self.queue.pop()
            return values

        self.front.step = step
        rows, event = pipe.step(self.front)
        self.assertEqual(rows, values)
        return event

    def test_submit_drain_and_new_submission_in_one_call(self):
        first = self.advance(self.prompt)
        middle = self.advance(self.decode, True, ("first",))
        done = self.advance(self.empty, True, ("second",))
        self.assertEqual(first["issue"], middle["drain"])
        self.assertEqual(middle["issue"], done["drain"])
        self.assertIsNone(done["issue"])
        empty = self.advance(None, True)
        self.assertEqual(empty, dict(issue=None, drain=None))
        # Actual work can span frontend calls. Require the exact scheduler counts
        # and place the visible token in the call that drained the corresponding row.
        events = [{0: e} for e in (first, middle, done)]
        batch = NS(
            calls=[(1, 2, {}), (4, 7, {"req": 1}), (9, 14, {"req": 2})], admitted={}, internal={}
        )
        trace = dict(
            replica=0,
            rows=[
                dict(first["issue"], start_ns=2, end_ns=5),
                dict(middle["issue"], start_ns=6, end_ns=10),
            ],
        )
        result = pipe.join(batch, events, trace, {"req": 0}, 2)
        self.assertEqual(result.calls, [(1, 7, {"req": 1}), (4, 14, {"req": 2})])
        for fault in ("early_output", "extra", "missing", "draft", "clock", "foreign", "idle"):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                b, e, t = deepcopy((batch, events, trace))
                if fault == "early_output":
                    b.calls[0][2]["req"] = 1
                elif fault == "extra":
                    t["rows"].append(t["rows"][0])
                elif fault == "missing":
                    e.pop()
                elif fault == "draft":
                    t["rows"][1]["drafts"] = {}
                elif fault == "clock":
                    t["rows"][1]["end_ns"] = 15
                elif fault == "foreign":
                    e[-1][0]["drain"] = first["issue"]
                else:
                    e[-1].clear()
                pipe.join(b, e, t, {"req": 0}, 2)

    def test_no_tokens_from_empty_or_undrained_work(self):
        self.advance(self.empty)
        with self.assertRaises(ValueError):
            self.advance(None, True, ["unexpected"])
        with self.assertRaises(ValueError):
            self.advance(self.prompt, False, ["premature"])

    def test_reject_queue_replacement_and_non_fifo_reorder(self):
        self.queue = deque((self.prompt, self.decode), maxlen=3)
        self.core.batch_queue, self.core.batch_queue_size = self.queue, 3
        self.front.step = lambda: self.queue.reverse() or []
        with self.assertRaises(ValueError):
            pipe.step(self.front)
        self.front.step = lambda: setattr(self.core, "batch_queue", deque(maxlen=3)) or []
        with self.assertRaises(ValueError):
            pipe.step(self.front)
