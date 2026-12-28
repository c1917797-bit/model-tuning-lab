import ast
from hashlib import sha256
import os
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import call, patch

from cold305 import derive, SOURCE
from test_intake297 import fixture


ORIGINAL = (Path(__file__).resolve().parents[2] /
            "plugin/q38_weave/candidates/0.2.2rc2/src/q38_weave/intake.py").read_bytes()


def load(data):
    module = ModuleType("q38_weave.intake")
    exec(compile(data, "q38_weave/intake.py", "exec"), vars(module))
    return module


def add(tail=1, n=415, first=17, client=0, **extra):
    ids = [first]*min(346, n) + [tail]*max(0, n-346)
    req = SimpleNamespace(client_index=client, num_prompt_tokens=n, prompt_token_ids=ids, **extra)
    return "add", (req,)


def engine(module):
    cls = fixture()
    module._install(cls, "add")
    e = cls()
    e._weave_intake = module._Intake()
    e.vllm_config.cache_config.block_size = 896
    return e


class Cold(unittest.TestCase):
    def setUp(self):
        self.module = load(derive(ORIGINAL))

    def test_exact_parent_and_no_extra_dependencies(self):
        self.assertEqual(sha256(ORIGINAL).hexdigest(), SOURCE)
        candidate = derive(ORIGINAL)
        self.assertEqual(candidate, derive(ORIGINAL))
        for invalid in (b"", ORIGINAL+b"\n", candidate):
            with self.assertRaises(ValueError):
                derive(invalid)
        def imports(source):
            return [ast.dump(node) for node in ast.walk(ast.parse(source))
                    if isinstance(node, (ast.Import, ast.ImportFrom))]
        self.assertEqual(imports(ORIGINAL), imports(candidate))

    def test_only_first_admitted_next_add_untouched(self):
        e = engine(self.module)
        a, b, c = add(), add(2, n=405), add(3)
        original = self.module._short_key
        seen = []
        def lookup(req, block):
            self.assertFalse(e.input_queue.mutex.locked())
            seen.append(req)
            return original(req, block)
        with patch.object(self.module, "_short_key", lookup):
            e.run(a, b, c)
        self.assertEqual(seen, [a[1][0], b[1][0]])
        self.assertEqual(e.order, [a])
        self.assertEqual(e.states, [(1, True)])
        self.assertEqual(list(e.input_queue.queue), [b, c])
        state = e._weave_intake
        self.assertTrue(state.cold_activated)
        self.assertFalse(state.activated or state.short_activated)
        self.assertIsNone(state.short.last_pair)
        self.assertTrue(all(x is not None for x in state.short.recent.values()))
        e.run()
        self.assertEqual(e.order, [a, b, c])
        self.assertEqual(e.states, [(1, True), (2, False)])
        self.assertEqual(list(state.short.recent.values()), [None])

    def test_unrelated_duplicate_unsupported_and_different_clients_pass_through(self):
        a, b = add(), add(2)
        missing = add(2)
        del missing[1][0].client_index
        overflow = add(2)
        overflow[1][0].prompt_token_ids[-1] = -1
        for rows in [(a,), (a, a), (a, a, b), (a, add(2, first=18), b),
                     (a, missing), (a, overflow), (a, add(2, client=None)),
                     (a, add(2, client=1)), (a, add(2, client=False)),
                     (add(client=-1), add(2, client=-1)), (a, add(2, n=224)),
                     (a, add(2, n=896)), (a, add(2, n=1200))]:
            e = engine(self.module)
            e.run(*rows)
            self.assertEqual(e.order, list(rows))
            self.assertEqual(e.states, [(len(rows), False)])
        for attr in ("cache_salt", "mm_features", "multi_modal_data", "prompt_embeds",
                     "lora_request", "encoder_prompt_token_ids", "resumable"):
            for rows in ((add(**{attr:True}), b), (a, add(2, **{attr:True}))):
                e = engine(self.module)
                e.run(*rows)
                self.assertEqual(e.order, list(rows))
                self.assertEqual(e.states, [(2, False)])

    def test_control_present_or_arrives_during_hash(self):
        a, b = add(), add(2)
        ctrl = ("abort", None)
        for rows in ((a, b, ctrl), (a, ctrl, b), (ctrl, a, b)):
            e = engine(self.module)
            e.run(*rows)
            self.assertEqual(e.order, list(rows))
            self.assertEqual(e.states, [(2, False)])
        e = engine(self.module)
        e.aborts_queue.put("cancel")
        e.run(a, b)
        self.assertEqual(e.states, [(2, False)])
        e = engine(self.module)
        original = self.module._short_key
        pending = True
        def late(req, block):
            nonlocal pending
            if req is b[1][0] and pending:
                pending = False
                self.assertFalse(e.input_queue.mutex.locked())
                self.assertIs(e.input_queue.queue[0], b)
                e.input_queue.put_nowait(ctrl)
            return original(req, block)
        with patch.object(self.module, "_short_key", late):
            e.run(a, b)
        self.assertEqual(e.order, [a, b, ctrl])
        self.assertEqual(e.states, [(2, False)])

    def test_prior_paths_take_precedence_and_no_stale_pair(self):
        e = engine(self.module)
        state = e._weave_intake
        state.block = 896
        a, b = add(), add(2)
        full = add(n=1200)
        for value in (a, b, full):
            state.remember(value[1][0])
        with patch.object(self.module, "_cold_neighbor", side_effect=AssertionError):
            e.run(a, b)
            self.assertTrue(state.short_activated)
            self.assertFalse(state.cold_activated)
            e.run()
            e.running = 0
            e.run(full, full)
            self.assertTrue(state.activated)
            self.assertFalse(state.cold_activated)
        e = engine(self.module)
        e.run(a)
        e.running = 0
        e.run(full, b)
        self.assertEqual(e.states, [(1, False), (2, False)])

    def test_no_success_message_on_error_and_only_one_at_idle(self):
        e = engine(self.module)
        e.fail = True
        with self.assertRaises(ValueError):
            e.run(add(), add(2))
        self.assertFalse(e._weave_intake.active)
        self.assertFalse(e._weave_intake.cold_activated)
        e = engine(self.module)
        e._notify_idle_state_callbacks = lambda: e.input_queue.put(add(n=100))
        with patch("builtins.print") as log:
            e.run(add(), add(2))
            e.run()
            log.assert_not_called()
            for _ in range(3):
                e.running = 0
                e.run()
            self.assertEqual(log.call_args_list, [
                call(f"q38_weave cold active pid={os.getpid()}", flush=True)])


if __name__ == "__main__":
    unittest.main()
