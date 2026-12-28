"""Functional tests for the standalone q38_weave intake module."""
from hashlib import sha256
import os
from pathlib import Path
from queue import Queue
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import intake297 as intake


class Again(Exception):
    pass


class Poller:
    def register(self, sock, mask):
        self.sock, self.mask = sock, mask

    def poll(self):
        self.sock.log.append("poll")
        return [(self.sock, self.mask)]


zmq = SimpleNamespace(Again=Again, ZMQError=Again, Poller=Poller, POLLIN=1, DONTWAIT=1,
                      DEALER=5, TYPE=16, RCVTIMEO=27)


class Socket:
    def __init__(self):
        self.timeout = -1
        self.log = []
        self.frames = []

    def getsockopt(self, key):
        return {16:5, 27:self.timeout}[key]

    def recv_multipart(self, *, copy, flags=0):
        self.log.append((copy, flags))
        value = self.frames.pop(0)
        if value is None:
            raise Again()
        return value


def add(first=7, n=5, **kwargs):
    req = SimpleNamespace(num_prompt_tokens=n, prompt_token_ids=[first]+[2]*(n-1), **kwargs)
    return "add", (req,)


def fixture():
    class Engine:
        def __init__(self):
            self.input_queue = Queue()
            self.aborts_queue = Queue()
            self.process_input_queue_block = True
            self.running = self.waiting = 0
            self.order = []
            self.states = []
            self.scheduler = SimpleNamespace(get_request_counts=lambda:(self.running, self.waiting))
            self.vllm_config = SimpleNamespace(
                parallel_config=SimpleNamespace(data_parallel_size=1, tensor_parallel_size=4,
                                                pipeline_parallel_size=1),
                cache_config=SimpleNamespace(block_size=4, enable_prefix_caching=True),
                speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=1))

        def process_input_sockets(self, addresses, coord, identity, ready):
            poller = zmq.Poller()
            for sock in addresses:
                poller.register(sock, zmq.POLLIN)
            self.poller = poller
            return ready(self)

        def is_running(self):
            return True

        def has_work(self):
            return bool(self.running + self.waiting)

        def _notify_idle_state_callbacks(self):
            pass

        def _handle_client_request(self, kind, value):
            self.order.append((kind, value))
            if kind == "add":
                self.waiting += 1

        def _process_input_queue(self):
            while not self.input_queue.empty():
                self._handle_client_request(*self.input_queue.get_nowait())

        def _process_engine_step(self):
            state = getattr(self, "_weave_intake", None)
            self.states.append((self.waiting, bool(state and state.active)))
            if getattr(self, "fail", False):
                raise ValueError("device error")
            self.running += self.waiting
            self.waiting = 0
            return "finished"

        def run(self, *items):
            for item in items:
                self.input_queue.put(item)
            self._process_input_queue()
            return self._process_engine_step()

    return Engine


class TestIntake(unittest.TestCase):
    def setUp(self):
        self.cls = fixture()
        intake._install(self.cls, "add")
        self.obj = self.cls()
        self.sock = Socket()

    def check(self, action):
        return self.obj.process_input_sockets([self.sock], None, b"id", action)

    def test_idle_announcement_and_native_tail(self):
        a = add()
        b = add(10)

        def run(e):
            self.assertEqual(e.run(b, a), "finished")
            e.running = 0
            e.run(a, a, b)
            self.assertEqual(e.input_queue.qsize(), 2)
            e.run()
            e.run(a)
            self.assertEqual(e.states, [(2, False), (1, True), (2, False), (1, False)])
            self.assertEqual(e.order, [b, a, a, a, b, a])
            self.assertFalse(e._weave_intake.active)
            log.assert_not_called()
            e._notify_idle_state_callbacks = lambda: e.input_queue.put(a)
            for _ in range(2):
                e.running = 0
                e.run()
            log.assert_called_once_with(f"q38_weave intake active pid={os.getpid()}", flush=True)

        with patch("builtins.print") as log:
            self.check(run)
        self.assertIsNone(self.obj._weave_intake)

    def test_control_abort_exceptions_and_order(self):
        a, ctrl = add(), ("abort", None)

        def run(e):
            e.run(a)
            e.running = 0
            e.run(a, ctrl, a)
            self.assertEqual(e.order[-3:], [a, ctrl, a])
            e.running = 0
            e.run(ctrl, a, a)
            self.assertEqual(e.order[-3:], [ctrl, a, a])
            e.running = 0
            e.aborts_queue.put("abort")
            e.run(a, a)
            self.assertEqual(e.states, [(1, False), (2, False), (2, False), (2, False)])
            e.aborts_queue.get_nowait()
            e.running = 0
            e.fail = True
            with self.assertRaisesRegex(ValueError, "device"):
                e.run(a)
            self.assertEqual(e.states[-1], (1, True))
            self.assertFalse(e._weave_intake.active)
            self.assertFalse(e._weave_intake.activated)

        self.check(run)

    def test_configuration_is_deferred_and_bounded(self):
        cfg = self.obj.vllm_config
        del self.obj.vllm_config

        def run(e):
            state = e._weave_intake
            self.assertFalse(state.enabled(e))
            e.vllm_config = cfg
            self.assertTrue(state.enabled(e))
            for i in range(350):
                state.remember(add(i)[1][0])
            self.assertEqual(len(state.recent), 256)
            state.remember(add(0)[1][0])
            self.assertFalse(state.seen)
            state.remember(add(0)[1][0])
            self.assertTrue(state.seen)
            state.remember(add(-1)[1][0])
            self.assertFalse(state.seen)

        self.check(run)
        for obj, attr, val in ((cfg.parallel_config, "data_parallel_size", 2),
                               (cfg.parallel_config, "pipeline_parallel_size", 2),
                               (cfg.parallel_config, "tensor_parallel_size", 1),
                               (cfg.cache_config, "enable_prefix_caching", False),
                               (cfg.speculative_config, "method", "eagle"),
                               (cfg.speculative_config, "num_speculative_tokens", 2)):
            with self.subTest(attr=attr), patch.object(obj, attr, val):
                self.assertFalse(intake._block(self.obj))
        for req in (add(n=4), add(n=9), add(cache_salt="private"), add(resumable=True),
                    add(mm_features=[1]), add(lora_request=True), add(prompt_embeds=object())):
            self.assertIsNone(intake._prefix(req[1][0], 4))
        self.assertEqual(intake._prefix(add(block_hashes=[b"opaque"])[1][0], 4)[0], "block")

    def test_only_single_blocking_dealer(self):
        def inert(obj):
            self.assertIsNone(getattr(obj, "_weave_intake", None))
            obj.running = 0
            obj.run(add(), add())
            self.assertEqual(obj.states[-1], (2, False))
        self.obj.process_input_sockets([self.sock], "coord", b"id", inert)
        self.obj.process_input_sockets([self.sock, Socket()], None, b"id", inert)
        class DP(self.cls):
            pass
        DP().process_input_sockets([self.sock], None, b"id", inert)
        self.sock.timeout = 20
        self.check(inert)
        self.assertIs(zmq.Poller, Poller)

    def test_nonblocking_delivery_falls_back_without_duplication(self):
        def run(e):
            self.sock.frames = [["cold"], ["add"], None, ["abort"]]
            def receive():
                return e.poller.poll()[0][0].recv_multipart(copy=False)
            self.assertEqual(receive(), ["cold"])
            e._weave_intake.active = True
            self.assertEqual(receive(), ["add"])
            self.assertEqual(receive(), ["abort"])
            self.assertEqual(self.sock.log, ["poll", (False, 0), (False, 1),
                                             (False, 1), "poll", (False, 0)])
            self.assertFalse(self.sock.frames)
        self.check(run)

    def test_pins_and_idempotence(self):
        cls = fixture()
        receiver = cls.process_input_sockets
        modules = {n:ModuleType(n) for n in ("vllm", "vllm.v1", "vllm.v1.engine")}
        core = sys.modules[__name__]
        modules["vllm.v1.engine"].core = core
        digest = sha256(Path(__file__).read_bytes()).hexdigest()
        with patch.dict(sys.modules, modules), patch.object(intake, "version", return_value="0.30.0"), \
                patch.object(core, "EngineCoreProc", cls, create=True), \
                patch.object(core, "EngineCoreRequestType", SimpleNamespace(ADD="add"), create=True):
            intake.register()
            self.assertIs(cls.process_input_sockets, receiver)
            with patch.object(intake, "_CORE", digest):
                with patch.object(intake, "version", return_value="0.29.0"):
                    intake.register()
                    self.assertIs(cls.process_input_sockets, receiver)
                intake.register()
                installed = cls.process_input_sockets
                self.assertIsNot(installed, receiver)
                intake.register()
                self.assertIs(cls.process_input_sockets, installed)


if __name__ == "__main__":
    unittest.main()
