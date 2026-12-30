"""Test 27B metadata bounds and actual low-peak CPU math on a tiny dense model."""

import importlib.metadata
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import switch_large_layout_cases as layouts

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_auto_cpu as cpu
    import switch_auto_native as native


class NativeBudget(unittest.TestCase):
    def setUp(self):
        cfg = SimpleNamespace(**layouts.fixture()["text_config"])
        self.runner = native.Native.__new__(native.Native)
        self.runner.model = Mock(config=cfg, training=False)
        self.runner.limit = cfg.max_position_embeddings

    def test_cpu_build_required_before_transformers_import(self):
        with patch.dict(
            sys.modules, torch=SimpleNamespace(__version__="2.10.0"), transformers=None
        ):
            with self.assertRaisesRegex(ValueError, "CPU-only"):
                native.Native(".", {})

    def test_logits_and_eager_attention_exceed_flat_margin(self):
        # 16 x 2048 full logits already exceed 30 GiB. One long prompt's
        # complete logits fit 256 GiB but its eager attention matrix does not.
        with patch.object(cpu, "_available", return_value=16 << 30):
            self.runner.preflight(1, 128, 512)
            with self.assertRaisesRegex(ValueError, "memory"):
                self.runner.preflight(16, 2048, 512)
        with patch.object(cpu, "_available", return_value=256 << 30):
            self.runner.preflight(16, 2048, 512)
            with self.assertRaisesRegex(ValueError, "memory"):
                self.runner.preflight(1, 131072, 512)

    def test_budget_boundary_batch_padding_and_generation_cap(self):
        check = self.runner.preflight
        with patch.object(cpu, "_available", return_value=256 << 30) as available:
            budget = check(5, 192, 512)
            available.return_value = budget
            self.assertEqual(check(5, 192, 512), budget)
            for args in ((6, 192, 512), (5, 193, 512), (5, 192, 513)):
                with self.assertRaisesRegex(ValueError, "memory"):
                    check(*args)
            available.return_value -= 1
            with self.assertRaisesRegex(ValueError, "memory"):
                check(5, 192, 512)

    def test_padded_b16_both_arms_fit_only_in_low_peak_mode(self):
        check = self.runner.preflight
        with patch.object(cpu, "_available", return_value=75 << 30) as available:
            with self.assertRaisesRegex(ValueError, "memory"):
                check(16, 3986, 512)
            self.runner.low_peak = True
            needed = check(16, 3986, 512)
            # Both arms budget persistent GDN state and a growing FP32 KV cache.
            states = 48 * 48 * 128 * 128
            kv = 16 * 2 * (3986 + 512) * 4 * 256
            self.assertGreater(needed, 4 * 16 * (kv + states))
            available.return_value = needed - 1
            with self.assertRaisesRegex(ValueError, "memory"):
                check(16, 3986, 512)
            # The host can still run out of memory for the shared full masks.
            available.return_value = 256 << 30
            with self.assertRaisesRegex(ValueError, "memory"):
                check(1, 131072, 512)

    def test_fixed_business_widths_for_longest_verified_request(self):
        # The observed length is a token count, not the prompt. Size all four
        # widths without allocating model weights or claiming a measured peak.
        text_bytes = 4 * 26_895_998_464
        gib = 1 << 30
        widths = (1, 5, 8, 16)
        with patch.object(cpu, "_available", return_value=512 * gib):
            totals = [(text_bytes + self.runner.preflight(b, 3986, 512)) / gib for b in widths]
        self.assertEqual([round(x, 3) for x in totals], [115.333, 171.885, 214.298, 327.402])
        with patch.object(cpu, "_available", return_value=256 * gib - text_bytes):
            for batch in widths[:-1]:
                self.runner.preflight(batch, 3986, 512)
            with self.assertRaisesRegex(ValueError, "memory"):
                self.runner.preflight(16, 3986, 512)

    def test_invalid_budget_precedes_memory_query(self):
        with patch.object(cpu, "_available") as available:
            for args in (
                (True, 8, 2),
                (17, 8, 2),
                (1, True, 2),
                (1, 0, 2),
                (1, 1, False),
                (1, 1, 0),
                (1, 262144, 1),
            ):
                with self.assertRaises(ValueError):
                    self.runner.preflight(*args)
            available.assert_not_called()

    def test_every_forward_rechecks_before_allocating_even_for_last_projection(self):
        torch = Mock()
        with (
            patch.dict(sys.modules, torch=torch),
            patch.object(cpu, "_available", return_value=256 << 30) as available,
        ):
            self.runner.preflight(1, 64, 3)
            available.return_value = 0
            for optimized in (False, True):
                with self.assertRaisesRegex(ValueError, "memory"):
                    self.runner.forward([[7] * 64], optimized=optimized)
            self.assertEqual(available.call_count, 3)
            torch.tensor.assert_not_called()
            self.runner.model.assert_not_called()

    def test_cached_step_uses_full_mask_span(self):
        torch = Mock()
        with (
            patch.dict(sys.modules, torch=torch),
            patch.object(cpu, "_available", return_value=256 << 30) as available,
        ):
            available.return_value = self.runner.preflight(1, 1, 1)
            with self.assertRaisesRegex(ValueError, "memory"):
                self.runner.forward([[7]], mask=[[1] * 512], cache=object(), cached=True)
            for mask in (None, [[1]], [[1, 1], [1]]):
                with self.assertRaisesRegex(ValueError, "mask"):
                    self.runner.forward([[7]], mask=mask, cache=object(), cached=True)
            torch.tensor.assert_not_called()
            self.runner.model.assert_not_called()


class LowPeakCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        env = patch.dict(
            os.environ,
            TORCH_DEVICE_BACKEND_AUTOLOAD="0",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_OFFLINE="1",
        )
        env.start()
        cls.addClassCleanup(env.stop)
        try:
            if importlib.metadata.version("transformers") != "4.57.6":
                raise unittest.SkipTest("requires the local Qwen3Next reference")
            import torch
        except (importlib.metadata.PackageNotFoundError, ModuleNotFoundError):
            raise unittest.SkipTest("missing local model dependencies")
        if torch.__version__ != "2.8.0+cpu":
            raise unittest.SkipTest("tested CPU reference requires torch 2.8.0+cpu")
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        import switch_auto_stream_cases as toy

        model = toy._reference(719).requires_grad_(False)
        with patch.object(native, "_text", return_value=model) as load:
            self.runner = native.Native(".", dict(weights_sha256="7" * 64), low_peak=True)
            self.assertIs(load.call_args.kwargs["low_peak"], True)
            self.assertTrue(self.runner.metadata["low_peak"])
        self.addCleanup(self.runner.close)
        free = patch.object(cpu, "_available", return_value=8 << 30)
        free.start()
        self.addCleanup(free.stop)

    def run_pair(self, ids, mask, *, low_peak, optimized):
        import torch

        r = self.runner
        r.low_peak = low_peak
        r.model.config._attn_implementation = "sdpa" if low_peak else "eager"
        backbone, head = [], []
        hooks = [
            r.model.model.register_forward_pre_hook(
                lambda m, a, kw: backbone.append(tuple(kw["input_ids"].shape)), with_kwargs=True
            ),
            r.model.lm_head.register_forward_pre_hook(
                lambda m, a: head.append(tuple(a[0].shape[:2]))
            ),
        ]
        try:
            with torch.device("cpu"):
                first, cache = r.forward(
                    ids, optimized=optimized, mask=mask, cached=True, profile=True
                )
                self.assertGreater(r.last_profile_ns["lm_head"], 0)
                next_ids = [[i] for i in first.argmax(-1).tolist()]
                follow, _ = r.forward(
                    next_ids,
                    optimized=optimized,
                    mask=[row + [1] for row in mask],
                    cached=True,
                    cache=cache,
                )
        finally:
            for hook in hooks:
                hook.remove()
        self.assertEqual(backbone, [(16, 73), (16, 1)])
        expected = [1] if optimized else ([32, 32, 9] if low_peak else [73])
        self.assertEqual(head, [(16, x) for x in expected + [1]])
        return first, follow

    def test_whole_batch_single_backbone_and_exact_projection_coverage(self):
        import torch

        ids = [[(i + j) % 256 for i in range(73)] for j in range(16)]
        masks = [[int(i >= j % 3) for i in range(73)] for j in range(16)]
        ref = self.run_pair(ids, masks, low_peak=False, optimized=False)
        for optimized in (False, True):
            pair = self.run_pair(ids, masks, low_peak=True, optimized=optimized)
            for got, expected in zip(pair, ref):
                torch.testing.assert_close(got, expected, rtol=0, atol=1e-5)
                self.assertTrue(torch.equal(got.argmax(-1), expected.argmax(-1)))

    def test_absolute_causal_rows_and_grouped_query_heads(self):
        import torch
        from torch.nn.functional import scaled_dot_product_attention

        rng = torch.Generator(device="cpu").manual_seed(7)
        q, k, v = [torch.randn(2, h, 137, 8, generator=rng, device="cpu") for h in (4, 2, 2)]
        # A local causal mask per tile loses the absolute offsets at 64 and 128.
        ref = scaled_dot_product_attention(
            q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1), is_causal=True
        )
        got = native._tiles(q, k, v, is_causal=True, enable_gqa=True)
        torch.testing.assert_close(got, ref, rtol=0, atol=1e-5)
        with self.assertRaisesRegex(ValueError, "GQA"):
            native._tiles(q, k, v)
        with self.assertRaisesRegex(ValueError, "mask"):
            native._tiles(q[:, :, :3], k, v, is_causal=True, enable_gqa=True)

    def test_refuse_unbounded_eager_fallback_and_restore_dispatch(self):
        import torch

        r = self.runner
        r.model.config._attn_implementation = "eager"
        with self.assertRaisesRegex(ValueError, "SDPA"):
            r.forward([[1, 2, 3]], profile=True)
        self.assertFalse(r.model.lm_head._forward_hooks)
        r.model.config._attn_implementation = "sdpa"
        with patch.object(native, "_tiles", side_effect=RuntimeError("test interrupt")):
            with self.assertRaisesRegex(RuntimeError, "test interrupt"):
                r.forward([[1, 2, 3]], profile=True)
            # Restoring this thread's ordinary dispatcher must not need another run.
            x = torch.ones(1, 1, 1, 8, device="cpu")
            self.assertTrue(
                torch.equal(torch.nn.functional.scaled_dot_product_attention(x, x, x), x)
            )
        self.assertFalse(r.model.lm_head._forward_hooks)
        r.low_peak = False
        r.model.config._attn_implementation = "eager"
        self.assertEqual(tuple(r.forward([[1, 2, 3]])[0].shape), (1, 259))
