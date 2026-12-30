"""Memory guard tests with 27B metadata only. Never allocate a 27B tensor."""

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
