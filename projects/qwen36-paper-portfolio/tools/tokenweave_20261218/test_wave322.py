"""Use native-order fake dispatches. No sleeping, device, model, or answer data."""
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_cold305 import add, load
from test_idle315 import CheckedQueue
from test_intake297 import fixture
from wave322 import derive, SOURCE


ORIGINAL = (Path(__file__).resolve().parents[2] /
            "plugin/q38_weave/candidates/0.2.2rc4/src/q38_weave/intake.py").read_bytes()


def engine(module):
    cls = fixture()
    step = cls._process_engine_step

    class Executor:
        def execute_model(self, schedule, *, non_block):
            e.calls.append((schedule, non_block))
            for value in e.early:
                e.input_queue.put(value)
            if e.error:
                raise RuntimeError("native failure")
            return self

    def run(e):
        if e.launch:
            for _ in range(e.launch):
                result = e.model_executor.execute_model("sched", non_block=e.non_block)
                assert result is e.model_executor
            for value in e.late:
                e.input_queue.put(value)
            e.launch = 0
        return step(e)
    cls._process_engine_step = run
    module._install(cls, "add")
    e = cls()
    e.input_queue = CheckedQueue()
    e.vllm_config.cache_config.block_size = 896
    e.vllm_config.scheduler_config = SimpleNamespace(max_num_batched_tokens=8064)
    e.scheduler.max_num_running_reqs = 32
    e._weave_intake = module._Intake()
    e.model_executor = Executor()
    e.error = False
    e.non_block = True
    e.calls = []
    e.launch = 0
    return e


def burst(e, n=8, sizes=(350,)*24, client=0, calls=1, with_second=True):
    e.running = 0
    messages = [add(n=310, first=40, client=client)]
    messages.extend(add(n=size, first=100+i, client=client) for i, size in enumerate(sizes))
    e.early, e.late = messages[1:n+1], messages[n+1:]
    e.launch = calls
    before = len(e.order)
    e.run(messages[0])
    assert "execute_model" not in vars(e.model_executor)
    if with_second:
        e.run()
        if e.input_queue.qsize():
            e.run()
        assert e.order[before:] == (messages if calls == 1 else messages[:1])
    return e._weave_intake.wave


class FirstLaunch(unittest.TestCase):
    def setUp(self):
        self.module = load(derive(ORIGINAL))
        log = patch("builtins.print")
        self.log = log.start()
        self.addCleanup(log.stop)

    def test_derivation_is_sealed(self):
        self.assertEqual(sha256(ORIGINAL).hexdigest(), SOURCE)
        candidate = derive(ORIGINAL)
        self.assertEqual(candidate, derive(ORIGINAL))
        for invalid in [bytearray(ORIGINAL), ORIGINAL+b" ", candidate]:
            with self.assertRaises(ValueError):
                derive(invalid)

    def test_repeat_pressure_follows_launch_not_a_count(self):
        e = engine(self.module)
        first = burst(e, n=3)
        self.assertEqual((first.pressure, first.previous, first.adopted), (True, False, False))
        self.log.assert_not_called()
        self.assertEqual(e.states, [(1, False), (24, False)])
        for i, n in enumerate((4, 8, 15), 1):
            w = burst(e, n)
            self.assertTrue(w.valid and w.pressure and w.previous and w.adopted)
            self.assertEqual(e.states[-3:], [(1, False), (n, False), (24-n, False)])
            self.assertEqual(e.input_queue.blocking, i+1)
            self.assertEqual(len(self.log.call_args_list), i)
        self.assertEqual(e.calls, [("sched", True)]*4)
        logs = [json.loads(c.args[0].removeprefix("q38_weave wave "))
                for c in self.log.call_args_list]
        self.assertEqual(logs[-1], dict(pid=os.getpid(), previous=True, snapshot=8,
                                       ready=24, pressure=True, adopted=True, valid=True))

    def test_not_full_enough_and_overflow_and_client_switch(self):
        for sizes, n in (((300,)*23, 8), ((310,)*31, 8), ((350,)*24, 0),
                         ((350,)*24, 24), ((350,)*24, 23), ((351,)*24, 1)):
            e = engine(self.module)
            burst(e)
            w = burst(e, n, sizes)
            self.assertFalse(w.adopted)
            self.assertEqual(e.states[-1], (len(sizes), False))
        e = engine(self.module)
        burst(e)
        self.assertFalse(burst(e, client=1).adopted)
        self.assertFalse(burst(e, client=0).adopted)
        self.assertTrue(burst(e).adopted)
        self.assertFalse(burst(e, sizes=(350,)*7).pressure)
        self.assertFalse(burst(e).adopted)

    def test_control_cancel_and_unsupported_are_native(self):
        for message in (("UTILITY", None), ("ABORT", None), add(client=1),
                        add(cache_salt="salt"), add(mm_features=[1]), add(n=896),
                        add(prompt_embeds=object()), add(priority=2)):
            e = engine(self.module)
            burst(e)
            w = burst(e, with_second=False)
            e.input_queue.put(message)
            e.run()
            self.assertFalse(w.valid or w.adopted)
            self.assertEqual(e.order[-1], message)
            self.assertEqual(e.states[-1], (24 + int(message[0] == "add"), False))
        for mode in ("abort", "limit", "blocks", "shape", "stop"):
            e = engine(self.module)
            burst(e)
            w = burst(e, with_second=False)
            if mode == "abort":
                e.aborts_queue.put("cancel")
            if mode == "limit":
                del e.scheduler.max_num_running_reqs
            if mode == "blocks":
                del e.vllm_config.scheduler_config
            if mode == "shape":
                e.running += 1
            if mode == "stop":
                e.is_running = lambda: False
            e.run()
            self.assertFalse(w.valid or w.adopted)
            self.assertEqual(e.states[-1], (24, False))

    def test_native_launch_ownership_and_exception(self):
        e = engine(self.module)
        burst(e)
        e.non_block = False
        self.assertFalse(burst(e).adopted)
        e.non_block = True
        self.assertFalse(burst(e, calls=0).valid)
        e.error = True
        with self.assertRaisesRegex(RuntimeError, "native failure"):
            burst(e)
        self.assertNotIn("execute_model", vars(e.model_executor))
        e = engine(self.module)
        old = e.model_executor.execute_model
        e.model_executor.execute_model = old
        e.early = e.late = []
        e.launch = 2
        e.run(add())
        self.assertIs(e.model_executor.execute_model, old)
        self.assertFalse(e._weave_intake.wave.valid)

    def test_rc4_priority_and_busy_flow(self):
        for warm in ("short", "full", "cold"):
            e = engine(self.module)
            burst(e)
            e.running = 0
            state = e._weave_intake
            a, b = add(), add(2)
            if warm == "full":
                a = b = add(n=1000)
                state.remember(a[1][0])
            if warm == "short":
                for msg in (a, b):
                    state.remember(msg[1][0])
            e.run(("UTILITY", None), a, b)
            self.assertEqual(e.states[-1], (1, True))
            self.assertIsNone(state.wave)
            self.assertTrue({"cold": state.cold_activated, "full": state.activated,
                             "short": state.short_activated}[warm])
            e.run()
            self.assertEqual(e.states[-1], (1, False))
        e = engine(self.module)
        e.run(add(), add(first=18))
        self.assertEqual(e.states, [(2, False)])
        self.assertFalse(e._weave_intake.wave.valid)

    def test_new_control_during_prefix_goes_back_to_drain(self):
        e = engine(self.module)
        burst(e)
        w = burst(e, with_second=False)
        original = e._handle_client_request
        control = ("UTILITY", None)
        def dispatch(*args):
            e._handle_client_request = original
            original(*args)
            e.input_queue.put(control)
        e._handle_client_request = dispatch
        e.run()
        self.assertEqual(e.order[-1], control)
        self.assertEqual(e.states[-1], (24, False))
        self.assertFalse(w.valid or w.adopted)


if __name__ == "__main__":
    unittest.main()
