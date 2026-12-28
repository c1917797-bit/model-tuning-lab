import ast
from hashlib import sha256
import os
from pathlib import Path
from queue import Queue
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import call, patch

from subblock301 import derive, SOURCE


ORIGINAL = Path(__file__).with_name("intake297.py").read_bytes()


def load(data):
    module = ModuleType("q38_weave.intake")
    exec(compile(data, "q38_weave/intake.py", "exec"), vars(module))
    return module


def text(prefix=1, tail=7, n=5, block=16, **fields):
    ids = [prefix]*min(block//4, n) + [tail]*max(0, n-block//4)
    return SimpleNamespace(num_prompt_tokens=n, prompt_token_ids=ids, **fields)


class Shared(unittest.TestCase):
    def setUp(self):
        self.module = load(derive(ORIGINAL))
        self.state = self.module._Intake()
        self.state.block = 16

    def seen(self, *args, **kwargs):
        self.state.remember(text(*args, **kwargs))
        return self.state.short_seen

    def test_exact_input_and_standalone(self):
        self.assertEqual(sha256(ORIGINAL).hexdigest(), SOURCE)
        candidate = derive(ORIGINAL)
        self.assertEqual(candidate, derive(ORIGINAL))
        for invalid in (b"", ORIGINAL + b"\n", candidate, ORIGINAL.replace(b"\n", b"\r\n")):
            with self.assertRaises(ValueError):
                derive(invalid)
        def imports(data):
            return [ast.dump(n) for n in ast.walk(ast.parse(data))
                    if isinstance(n, (ast.Import, ast.ImportFrom))]
        self.assertEqual(imports(candidate), imports(ORIGINAL))

    def test_prior_distinct_tails_only(self):
        for _ in range(300):
            self.assertFalse(self.seen())
        self.assertFalse(self.seen(tail=8))
        self.assertTrue(self.seen())
        self.assertTrue(self.seen(tail=9, n=12))
        self.assertFalse(self.seen(prefix=2))
        self.assertFalse(self.module._SharedPrefixes().observe(text(), 16))
        self.assertFalse(self.state.recent)

    def test_distinct_prefix_eviction_and_refresh(self):
        for p in range(256):
            self.assertFalse(self.seen(p, 1))
            self.assertFalse(self.seen(p, 2))
        for _ in range(300):
            self.assertTrue(self.seen(0))
        self.assertFalse(self.seen(256))
        self.assertTrue(self.seen(0))
        self.assertFalse(self.seen(1))
        self.assertEqual(len(self.state.short.recent), 256)
        for key, value in self.state.short.recent.items():
            self.assertIsInstance(key, bytes)
            self.assertTrue(value is None or isinstance(value, bytes))

    def test_boundaries_and_no_cache_domain_crossing(self):
        for n in (0, 4, 16, 17, 200):
            self.assertFalse(self.seen(n=n))
        for name, value in (("lora_request", 1), ("prompt_embeds", object()),
                            ("mm_features", [1]), ("mm_hashes", ("digest",)),
                            ("multi_modal_data", {"m":1}), ("multi_modal_inputs", [2]),
                            ("encoder_prompt_token_ids", [3]), ("resumable", True),
                            ("cache_salt", "tenant"), ("cache_salt", "")):
            self.assertFalse(self.seen(**{name:value}))
        self.assertFalse(self.seen(prefix=-1))
        self.assertFalse(self.state.short.recent)
        self.assertFalse(self.seen(n=5))
        self.assertFalse(self.seen(n=15))
        self.assertTrue(self.seen(n=6))
        self.assertFalse(self.seen(cache_salt="another"))
        self.assertFalse(self.seen(mm_features=[2]))
        for n in (224, 225, 413, 485, 895, 896):
            req = text(n=n, block=896)
            self.assertEqual(self.module._short_key(req, 896) is not None, 224 < n < 896)

    def test_full_path_and_its_lru_are_unaffected(self):
        reference = load(ORIGINAL)._Intake()
        reference.block = 16
        rows = [text(p, n=24) for p in range(270)] + [text(20, n=24), text(1, n=32)]
        rows.extend(text(2, n=17, block_hashes=[b"opaque"]) for _ in range(2))
        for i, req in enumerate(rows):
            for tail in (1, 2, 3):
                self.seen(prefix=i, tail=tail)
            reference.remember(req)
            self.state.remember(req)
            self.assertFalse(self.state.short_seen)
            self.assertEqual(reference.seen, self.state.seen)
            self.assertEqual(reference.recent, self.state.recent)

    def test_single_hot_step_fifo_and_once_only_messages(self):
        class Engine:
            process_input_queue_block = True
            running = waiting = 0
            input_queue = Queue()
            aborts_queue = Queue()
            order = []
            def process_input_sockets(self):
                raise AssertionError("not a socket test")
            def is_running(self):
                return True
            def has_work(self):
                return bool(self.running + self.waiting)
            def _notify_idle_state_callbacks(self):
                if self.input_queue.empty():
                    self.input_queue.put(("add", (text(99),)))
            def _handle_client_request(self, kind, value):
                self.order.append((kind, value))
                if kind == "add":
                    self.waiting += 1
            def _process_input_queue(self):
                while not self.input_queue.empty():
                    self._handle_client_request(*self.input_queue.get_nowait())
            def _process_engine_step(self):
                self.running += self.waiting
                self.waiting = 0
                return self._weave_intake.active
            def submit(self, *rows):
                for row in rows:
                    self.input_queue.put(row)
                self._process_input_queue()
                return self._process_engine_step()

        self.module._install(Engine, "add")
        e = Engine()
        e._weave_intake = self.state
        e.scheduler = SimpleNamespace(get_request_counts=lambda:(e.running, e.waiting))
        a = ("add", (text(tail=1),))
        b = ("add", (text(tail=2),))
        full = ("add", (text(n=18),))
        ctrl = ("abort", None)
        with patch("builtins.print") as log:
            self.assertFalse(e.submit(a, b, full))
            e.running = 0
            self.assertFalse(e.submit(a, ctrl, b))
            e.running = 0
            self.assertTrue(e.submit(a, b))
            self.assertEqual(e.input_queue.qsize(), 1)
            self.assertFalse(e.submit())
            self.assertEqual(e.order, [a, b, full, a, ctrl, b, a, b])
            e.running = 0
            self.assertTrue(e.submit(full))
            log.assert_not_called()
            for _ in range(3):
                e.running = 0
                e.submit()
            self.assertEqual(log.call_args_list, [
                call(f"q38_weave intake active pid={os.getpid()}", flush=True),
                call(f"q38_weave subblock active pid={os.getpid()}", flush=True)])


if __name__ == "__main__":
    unittest.main()
