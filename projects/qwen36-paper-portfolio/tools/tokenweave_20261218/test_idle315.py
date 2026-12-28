"""Reproduce the rc3 bypass and check the same cold pair with S311."""
from hashlib import sha256
from pathlib import Path
from queue import Queue
import unittest

from idle315 import derive, SOURCE
import pressure311
from test_cold305 import add, engine, load


ORIGINAL = (Path(__file__).resolve().parents[2] /
            "plugin/q38_weave/candidates/0.2.2rc3/src/q38_weave/intake.py").read_bytes()


class CheckedQueue(Queue):
    """Fail on any extra wait. Optionally publish receiver state inside idle get."""
    def __init__(self, callback=None):
        super().__init__()
        self.callback = callback
        self.blocking = 0

    def get(self, block=True, timeout=None):
        if block:
            self.blocking += 1
            if self.callback:
                callback, self.callback = self.callback, None
                callback()
        if timeout is not None or self.empty():
            raise AssertionError("extra wait")
        return super().get(block=False)


def exercise(source, controls, late_receiver=False):
    e = engine(load(source))
    cls = type(e)
    cls.preprocess_add_request = lambda self, request: (request, None)
    records = []
    pressure311.install(cls, "add", records.append)
    prior = e._weave_intake
    callback = None
    if late_receiver:
        del e._weave_intake
        callback = lambda: setattr(e, "_weave_intake", prior)
    e.input_queue = CheckedQueue(callback)
    pair = [("add", e.preprocess_add_request(msg[1][0])) for msg in (add(), add(2, n=405))]
    e.run(*controls, *pair)
    first = len(e.order) - len(controls)
    e.run()
    if e.order != [*controls, *pair]:
        raise AssertionError("lost or reordered input")
    return first, records, e.input_queue.blocking


class Idle(unittest.TestCase):
    def setUp(self):
        self.code = derive(ORIGINAL)
        self.module = load(self.code)

    def test_pinned_input_and_unchanged_non_intake_paths(self):
        self.assertEqual(sha256(ORIGINAL).hexdigest(), SOURCE)
        self.assertEqual(self.code, derive(ORIGINAL))
        for invalid in (self.code, b"", ORIGINAL+b"\n"):
            with self.assertRaises(ValueError):
                derive(invalid)
        self.assertEqual(self.code.split(b"    @wraps(drain)")[0], ORIGINAL.split(b"    @wraps(drain)")[0])
        self.assertEqual(self.code.split(b"        pair, state.short.last_pair")[1],
                         ORIGINAL.split(b"        pair, state.short.last_pair")[1])

    def test_pressure_utility_then_pair(self):
        controls = [("UTILITY", None), ("WAKEUP", None)]
        old_count, old, _ = exercise(ORIGINAL, controls)
        self.assertEqual(old_count, 2)
        self.assertFalse(old[0]["activated"])
        for count in (0, 1, 2):
            first, records, gets = exercise(self.code, controls[:count])
            self.assertEqual((first, gets), (1, count+1))
            entry, = records
            self.assertEqual((entry["first"], entry["left"]), (1, 1))
            self.assertTrue(entry["activated"] and entry["cold"] and entry["solo"])

    def test_receiver_published_after_idle_start(self):
        for controls in ([], [("UTILITY", None)]):
            first, rows, gets = exercise(self.code, controls, True)
            self.assertEqual((first, gets), (1, 1+len(controls)))
            self.assertTrue(rows[0]["activated"])

    def test_control_between_adds_and_abort_priority(self):
        a, b = add(), add(2)
        utility, abort = ("UTILITY", None), ("abort", None)
        for items in ((a, utility, b), (a, b, abort), (abort, a, b), (utility, a, abort, b)):
            e = engine(self.module)
            e.input_queue = CheckedQueue()
            e.run(*items)
            self.assertEqual(e.order, list(items))
            self.assertEqual(e.states, [(2, False)])
        e = engine(self.module)
        e.aborts_queue.put("pending")
        e.run(utility, a, b)
        self.assertEqual(e.states, [(2, False)])

    def test_hot_and_single_and_unsupported(self):
        utility = ("UTILITY", None)
        for req, seeds in ((add(n=1100), [add(n=1100)]), (add(), [add(), add(2)])):
            e = engine(self.module)
            e.input_queue = CheckedQueue()
            e._weave_intake.block = 896
            for seed in seeds:
                e._weave_intake.remember(seed[1][0])
            e.run(utility, req, req)
            self.assertEqual(e.states, [(1, True)])
            self.assertFalse(e._weave_intake.cold_activated)
            self.assertEqual(e.input_queue.qsize(), 1)
            e.run()
            self.assertEqual(e.states[-1], (1, False))
        for items in ((add(),), (add(n=1), add(2)), (add(), add(2, client=1))):
            e = engine(self.module)
            e.input_queue = CheckedQueue()
            e.run(utility, *items)
            self.assertEqual(e.states, [(len(items), False)])
            self.assertEqual(e.input_queue.blocking, 2)

    def test_exit_busy_unknown_and_nonblocking(self):
        for mode in ("exit", "work", "unknown", "nonblocking", "no_socket"):
            e = engine(self.module)
            e.input_queue = CheckedQueue()
            if mode == "exit":
                e.is_running = lambda: not e.order
            if mode == "work":
                e.has_work = lambda: bool(e.order)
            if mode == "unknown":
                del e.vllm_config
            if mode == "nonblocking":
                e.process_input_queue_block = False
            if mode == "no_socket":
                del e._weave_intake
            e.run(("UTILITY", None), add(), add(2))
            self.assertEqual(e.states, [(2, False)])
            self.assertFalse(e.input_queue.qsize())


if __name__ == "__main__":
    unittest.main()
