"""Replay and real tiny CPU diagnostics for a fixed 16 + 1 token stream."""

from copy import deepcopy
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    import switch_onset_cache as onset
    import switch_prefill_delivery as delivery
    import switch_prefill_probe as probe


PINS = dict(evidence_sha256="e" * 64, commit="a" * 40)


class OnsetCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            if version("transformers") != "4.57.6":
                raise unittest.SkipTest("requires the pinned CPU extras")
            version("torch")
        except PackageNotFoundError as exc:
            raise unittest.SkipTest("optional local model dependency unavailable") from exc
        env = patch.dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TORCH_DEVICE_BACKEND_AUTOLOAD="0",
            HF_HUB_DISABLE_TELEMETRY="1",
        )
        env.start()
        cls.addClassCleanup(env.stop)
        import torch

        if torch.__version__ != "2.8.0+cpu":
            raise unittest.SkipTest("requires CPU-only torch 2.8.0")
        cls.torch = torch
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        root = Path(folder.name)
        cls.out = root / "delivery"
        delivery.build(cls.out, **PINS)
        with torch.device("cpu"), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(719)
            settings = SimpleNamespace(vocab_size=128, hidden_size=32, intermediate_size=64)
            _, cls.model = probe.target(root, settings)
            cls.ids = (torch.arange(16 * 17).reshape(16, 17) * 13 + 7) % 128

    def prefix(self, batch=1, cuts=(16,)):
        cache = None
        for part in self.ids[:batch, :16].split(cuts, dim=1):
            cache = probe._paths(self.model, part.contiguous(), cache).past_key_values
        return cache

    def observe(self, batch, cuts, patched):
        with (
            patch.dict(os.environ, {delivery.SWITCH: str(int(patched))}),
            self.torch.inference_mode(),
            delivery.applied(self.out, self.model, **PINS) as stats,
        ):
            cache = self.prefix(batch, cuts)
            before = onset.fingerprint(cache)
            token = self.ids[:batch, 16:]
            work = onset.fork_cache(cache)
            self.assertEqual(onset.fingerprint(work), before)
            report, logits = onset.profile(self.model, token, work)
            self.assertIsNone(sys.getprofile())
            self.assertEqual(report["before"], before)
            self.assertEqual(report["after"], onset.fingerprint(work))
            self.assertEqual(onset.fingerprint(cache), before)
            control = probe._paths(self.model, token.contiguous(), cache)
            self.assertTrue(self.torch.equal(logits, control.logits))
            self.assertEqual(report["after"], onset.fingerprint(control.past_key_values))
        self.assertTrue(stats["restored"])
        with patch.dict(sys.modules, {"torch": None}):
            summary = onset.validate(json.loads(json.dumps(report)), batch, patched)
        self.assertEqual(summary, report["summary"])
        self.assertEqual(summary["calls"], dict(kv_update=1, convolution=2, recurrence=2))
        self.assertTrue(summary["includes_compute"])
        self.assertEqual(summary["in_place_slots"], ["0.conv", "2.conv"])
        self.assertEqual(len(summary["replaced_slots"]), 4)
        self.assertEqual(
            summary["before_bytes"], batch * 2 * 4 * (544 * 4 + 4 * 8 * 128 + 2 * 16 * 8)
        )
        self.assertEqual(summary["after_bytes"] - summary["before_bytes"], batch * 128)
        self.assertEqual(summary["wall_ns"], sum(summary["exclusive_ns"].values()))
        self.assertFalse(report["performance_evidence"] or report["device_requested"])
        return report

    def test_native_and_patched_first_token(self):
        for batch, cuts, active in [
            (1, [16], False),
            (5, [8, 8], True),
            (8, [7] + [1] * 9, False),
            (16, [7, 7, 2], True),
        ]:
            with self.subTest(batch=batch):
                self.observe(batch, cuts, active)

    def test_independent_mutable_views_with_offset_and_holes(self):
        torch = self.torch
        with torch.inference_mode():
            cache = self.prefix(5)
            padded = torch.zeros(5, 2, 16, 11)[:, :, :, 2:10]
            padded.copy_(cache.key_cache[1])
            cache.key_cache[1] = padded
            self.assertNotEqual(padded.clone().stride(), padded.stride())
            before = onset.fingerprint(cache)
            other = onset.fork_cache(cache)
            self.assertEqual(onset.fingerprint(other), before)
            for key, value in vars(cache).items():
                if isinstance(value, list):
                    self.assertIsNot(getattr(other, key), value)
            for key, (field, i) in onset.SLOTS.items():
                x = getattr(other, field)[i]
                y = getattr(cache, field)[i]
                self.assertNotEqual(
                    x.untyped_storage().data_ptr(), y.untyped_storage().data_ptr(), key
                )
                x.add_(1)
            self.assertEqual(onset.fingerprint(cache), before)

    def test_reject_aliased_missing_or_wrong_prefix(self):
        with self.torch.inference_mode():
            with self.assertRaises(ValueError):
                onset.fork_cache(None)
            cache = self.prefix()
            cache.conv_states[0] = cache.conv_states[2]
            with self.assertRaises(ValueError):
                onset.fork_cache(cache)
            cache.conv_states[0] = None
            with self.assertRaises(ValueError):
                onset.fingerprint(cache)
            cache = probe._paths(self.model, self.ids[:1, :15], None).past_key_values
            before = onset.fingerprint(cache)
            with self.assertRaises(ValueError):
                onset.profile(self.model, self.ids[:1, 16:], cache)
            self.assertEqual(onset.fingerprint(cache), before)

    def test_replay_rejects_bad_intervals_layout_or_identity(self):
        report = self.observe(1, [16], False)
        for mutate in (
            lambda r: r["events"].pop(),
            lambda r: r["events"][1].update(start_ns=0),
            lambda r: r["events"][2].update(layer=True),
            lambda r: r["before"]["1.value"].update(shape=[1, 2, 17, 8]),
            lambda r: r["before"]["0.conv"].update(sha256="0" * 64),
            lambda r: r["after"]["2.conv"].update(offset=1),
            lambda r: r["after"]["0.recurrent"].update(stride=[0] * 4),
            lambda r: r["summary"].update(includes_compute=False),
            lambda r: r["updates"]["1.key"].update(mode="in_place"),
            lambda r: r.update(performance_evidence=True),
        ):
            changed = deepcopy(report)
            mutate(changed)
            with self.assertRaises(ValueError):
                onset.validate(changed, 1, False)
        for batch, patched in [(True, False), (1, True), (5, False), (1, 0)]:
            with self.assertRaises(ValueError):
                onset.validate(report, batch, patched)


if __name__ == "__main__":
    unittest.main()
