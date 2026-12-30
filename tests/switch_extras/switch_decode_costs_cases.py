"""Replay and real tiny CPU diagnostics for a fixed 16 + 8 token stream."""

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
    import switch_decode_costs as costs
    import switch_prefill_delivery as delivery
    import switch_prefill_probe as probe


PINS = dict(evidence_sha256="e" * 64, commit="a" * 40)


class DecodeCosts(unittest.TestCase):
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
            cls.ids = (torch.arange(16 * 24).reshape(16, 24) * 13 + 7) % 128

    def observe(self, active, batch, cuts):
        ids = self.ids[:batch]
        with (
            patch.dict(os.environ, {delivery.SWITCH: str(int(active))}),
            self.torch.inference_mode(),
            delivery.applied(self.out, self.model, **PINS) as stats,
        ):
            report, result = costs.profile(self.model, ids, cuts)
            self.assertIsNone(sys.getprofile())
            hits = 2 * sum(n > 1 for n in cuts[1:])
            self.assertEqual(stats["hit"], hits if active else 0)
            self.assertEqual(stats["fallback"], 2 * len(cuts) - hits if active else 0)
            cache, rows = None, []
            for block in ids.split(cuts, dim=1):
                out = probe._paths(self.model, block.contiguous(), cache)
                cache = out.past_key_values
                rows.append(out.logits)
            self.assertTrue(self.torch.equal(self.torch.cat(rows, dim=1), result))
        self.assertTrue(stats["restored"])
        self.assertEqual(list(result.shape), [batch, 24, 128])
        self.assertFalse(report["performance_evidence"] or report["device_requested"])
        with patch.dict(sys.modules, {"torch": None}):
            summary = costs.validate(json.loads(json.dumps(report)), batch, cuts, active)
        self.assertEqual(summary, report["summary"])
        for phase in ("prefill", "decode"):
            part = summary[phase]
            self.assertEqual(sum(part["exclusive_ns"].values()), part["wall_ns"])
            self.assertGreaterEqual(part["exclusive_ns"]["other"], 0)
            self.assertGreater(part["exclusive_ns"]["recurrence"], 0)
        self.assertEqual(summary["decode"]["calls"]["recurrent"], 16)
        self.assertEqual(summary["decode"]["calls"]["causal_conv1d_update"], 16)
        self.assertEqual([s["prefix"] for s in report["steps"][-8:]], list(range(17, 25)))
        self.assertEqual(
            [s["phase"] for s in report["steps"]], ["prefill"] * (len(cuts) - 8) + ["decode"] * 8
        )
        return report

    def test_prefill_singletons_are_not_decode(self):
        for active, batch, prefix in ((False, 1, [7] + [1] * 9), (True, 5, [1] * 16)):
            report = self.observe(active, batch, prefix + [1] * 8)
            calls = report["summary"]["prefill"]["calls"]
            self.assertEqual(calls["recurrent"], 2 * (len(prefix) - 1))
            self.assertEqual(calls["chunk"], 2)

    def test_chunk_continuation_and_unsplit_prefix(self):
        for active, batch, prefix in ((True, 8, [7, 7, 2]), (False, 16, [16])):
            report = self.observe(active, batch, prefix + [1] * 8)
            calls = report["summary"]["prefill"]["calls"]
            self.assertEqual(calls["seeded_chunk"], 4 if active else 0)
            self.assertEqual(calls["recurrent"], 0)

    def test_replay_rejects_lost_or_relabelled_events(self):
        cuts = [15, 1] + [1] * 8
        report = self.observe(False, 1, cuts)
        for mutate in (
            lambda r: r["steps"].pop(),
            lambda r: r["steps"][1].update(phase="decode"),
            lambda r: r["steps"][2].update(prefix=16),
            lambda r: r["steps"][2]["events"].pop(),
            lambda r: r["steps"][2]["events"][0].update(layer=False),
            lambda r: r["steps"][2]["events"][0].update(layer=2),
            lambda r: r["steps"][2]["events"][1].update(start_ns=0),
            lambda r: r["steps"][-1]["events"][-1].update(end_ns=2**63),
            lambda r: r["summary"]["decode"]["calls"].update(recurrent=15),
            lambda r: r["summary"]["prefill"].update(wall_ns=0),
            lambda r: r.update(performance_evidence=True),
        ):
            changed = deepcopy(report)
            mutate(changed)
            with self.assertRaises(ValueError):
                costs.validate(changed, 1, cuts, False)
        for batch, widths, patched in (
            (True, cuts, False),
            (1, cuts, True),
            (1, cuts, 0),
            (1, [15, True] + [1] * 8, False),
        ):
            with self.assertRaises(ValueError):
                costs.validate(report, batch, widths, patched)

    def test_reject_invalid_suffix_or_batch_before_trace(self):
        for batch, widths in (
            (1, [16] + [1] * 6 + [2]),
            (1, [17] + [1] * 7),
            (1, [16, 0] + [1] * 8),
            (2, [16] + [1] * 8),
        ):
            with self.assertRaises(ValueError):
                costs.profile(self.model, self.ids[:batch], widths)
            self.assertIsNone(sys.getprofile())


if __name__ == "__main__":
    unittest.main()
