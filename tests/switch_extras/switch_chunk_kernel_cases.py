"""GDN row pruning must preserve raw FP32 words, including both recurrent states."""

from contextlib import ExitStack
import importlib.metadata
import inspect
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
try:
    from switch_gdn_kernels import chunk
finally:
    sys.path.pop(0)


class Routing(unittest.TestCase):
    def test_unknown_callable_receives_arguments_unchanged(self):
        requests, marks = [], []
        token = object()

        def custom(*args, **kwargs):
            requests.append((args, kwargs))
            return token

        self.assertIs(chunk.make(custom, marks.append)(token, beta=token), token)
        self.assertEqual(requests, [((token,), dict(beta=token))])
        self.assertEqual(marks, ["fallback"])

    def test_only_the_row_loop_changes(self):
        for n in range(2, 64):
            self.assertEqual(chunk._rows(n, 1, 64), range(1, n))
            self.assertEqual(chunk._rows(n, 0, 1), range(1))


class NativeChunk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            versions = tuple(importlib.metadata.version(k) for k in ("torch", "transformers"))
        except importlib.metadata.PackageNotFoundError as e:
            raise unittest.SkipTest("optional local CPU dependencies missing") from e
        if versions not in (("2.8.0", "4.57.6"), ("2.8.0+cpu", "4.57.6")):
            raise unittest.SkipTest("requires the reviewed local runtime")
        env = patch.dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TORCH_DEVICE_BACKEND_AUTOLOAD="0",
            HF_HUB_DISABLE_TELEMETRY="1",
            USE_TF="0",
            USE_FLAX="0",
        )
        env.start()
        cls.addClassCleanup(env.stop)
        import torch

        if torch.__version__ != "2.8.0+cpu":
            raise unittest.SkipTest("only the reviewed CPU wheel is exercised")
        from transformers.models.qwen3_next import modeling_qwen3_next

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.torch = torch
        cls.module = modeling_qwen3_next
        cls.original = staticmethod(modeling_qwen3_next.torch_chunk_gated_delta_rule)

    def inputs(self, n):
        torch = self.torch
        gen = torch.Generator(device="cpu").manual_seed(7000 + n)

        def rand(*shape):
            return torch.rand(1, *shape, device="cpu", dtype=torch.float32, generator=gen)

        raw = rand(544, n)
        return dict(
            query=rand(n, 4, 8) - 0.5,
            key=rand(n, 4, 8) - 0.5,
            value=raw[:, 32:]
            .view(1, 4, 128, n)
            .permute(0, 3, 1, 2)
            .as_strided((1, n, 4, 128), (n, 1, n * 128, n)),
            g=-rand(n, 4) * 20,
            beta=rand(n, 4),
            initial_state=None,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )

    def same(self, expected, actual):
        self.assertEqual(len(expected), len(actual))
        for x, y in zip(expected, actual):
            if x is None:
                self.assertIsNone(y)
                continue
            self.assertEqual((x.shape, x.dtype, x.stride()), (y.shape, y.dtype, y.stride()))
            self.assertTrue(
                self.torch.equal(
                    x.contiguous().view(self.torch.uint8), y.contiguous().view(self.torch.uint8)
                )
            )

    def compare(self, args, expected):
        marks = []
        fn = chunk.make(self.original, marks.append)
        self.assertEqual(inspect.signature(fn), inspect.signature(self.original))
        before = self.original(**args)
        self.same(before, fn(**args))
        self.assertEqual(marks, [expected])

    def test_every_short_length_plus_chunk_boundaries(self):
        with self.torch.inference_mode():
            marks = []
            fn = chunk.make(self.original, marks.append)
            for n in (*range(1, 66), 127, 128):
                with self.subTest(length=n):
                    args = self.inputs(n)
                    marks.clear()
                    self.same(self.original(**args), fn(**args))
                    self.assertEqual(marks, ["hit" if 2 <= n < 64 else "fallback"])

    def test_actual_loop_arguments_and_signed_zero(self):
        with self.torch.no_grad():
            args = self.inputs(5)
            args["value"] = args["value"].contiguous().fill_(-0.0)
            args["beta"].fill_(1)
            args["g"].zero_()
            with patch.object(chunk, "_rows", wraps=chunk._rows) as spy:
                self.compare(args, "hit")
                self.assertEqual(spy.call_args_list, [call(5, 1, 64), call(5, 0, 1)])
            for n in (2, 63):
                edge = self.inputs(n)
                for v in ("value", "key", "query"):
                    edge[v].fill_(64)
                edge["g"].fill_(-256)
                edge["beta"].zero_()
                self.compare(edge, "hit")

    def test_source_domain_and_numerical_rejections(self):
        torch = self.torch
        args = self.inputs(5)
        self.compare(args, "fallback")  # grad mode
        with torch.no_grad():
            with torch.autocast("cpu"):
                self.compare(args, "fallback")
            with patch.object(chunk, "SOURCE", "0" * 64):
                self.compare(args, "fallback")
            q, v = args["query"], args["value"]
            for name, value in (
                ("query", q.double()),
                ("query", q.clone().requires_grad_()),
                ("query", q.clone().fill_(float("nan"))),
                ("key", q.clone().fill_(float("inf"))),
                ("value", v.clone().fill_(65)),
                ("value", v[..., :1].expand_as(v)),
                ("value", v[..., :64]),
                ("g", -args["g"]),
                ("g", args["g"] * 1000),
                ("beta", args["beta"] + 1),
                ("initial_state", torch.ones(1, 4, 8, 128, device="cpu")),
                ("output_final_state", False),
                ("use_qk_l2norm_in_kernel", False),
                ("chunk_size", 5),
            ):
                with self.subTest(arg=name):
                    self.compare({**args, name: value}, "fallback")
            marks = []
            with self.assertRaises(TypeError):
                chunk.make(self.original, marks.append)(**args, other_arg=True)
            self.assertEqual(marks, ["fallback"])

    def test_tiny_model_prefill_decode_and_removal(self):
        sys.path.insert(0, str(SCRIPTS))
        try:
            from switch_gdn_profile import CHUNK, LAYERS, _bind
            from switch_hybrid_cpu import target
            from switch_hybrid_study import PROMPT
            from switch_qwen_cpu import _paths
            from switch_state_capture import _cached, _round, weights
        finally:
            sys.path.pop(0)

        torch = self.torch
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(719)
            config, model = target(
                Path(tmp), SimpleNamespace(vocab_size=128, hidden_size=32, intermediate_size=64)
            )
        layers = list(model.model.layers)
        blocks = [layers[i].linear_attn for i in LAYERS]
        identity = weights(model)
        marks = []
        fn = chunk.make(self.original, marks.append)

        def run(n):
            prompt = (PROMPT * (1 + n // len(PROMPT)))[:n]
            spec = dict(decode_steps=3 if n == 5 else 0, layer_types=config.layer_types)
            return _round(model, layers, prompt, spec, _paths, _cached)["steps"]

        with torch.inference_mode():
            for n in (5, 16, 32, 63, 64, 65, 127, 128):
                with self.subTest(length=n):
                    native = run(n)
                    marks.clear()
                    with ExitStack() as stack:
                        for block in blocks:
                            self.assertIs(getattr(block, CHUNK), self.original)
                            stack.enter_context(_bind(block, CHUNK, fn))
                        self.assertEqual(run(n), native)
                    self.assertEqual(run(n), native)
                    self.assertEqual(marks, ["hit" if n < 64 else "fallback"] * 2)
                    self.assertEqual(weights(model), identity)
                    self.assertIs(self.module.torch_chunk_gated_delta_rule, self.original)
                    self.assertNotIn("range", vars(self.module))


if __name__ == "__main__":
    unittest.main()
