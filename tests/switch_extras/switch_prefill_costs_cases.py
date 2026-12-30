"""Check real CPU call boundaries and replay invariants without performance assertions."""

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
    import switch_prefill_costs as costs
    import switch_prefill_delivery as delivery
    import switch_prefill_probe as probe


PINS = dict(evidence_sha256="e" * 64, commit="a" * 40)
CUTS = [7, 7, 2, 1]


class PrefillCosts(unittest.TestCase):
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

    def observe(self, active, batch, cuts):
        ids = self.ids[:batch]
        with (
            patch.dict(os.environ, {delivery.SWITCH: str(int(active))}),
            self.torch.inference_mode(),
            delivery.applied(self.out, self.model, **PINS) as stats,
        ):
            report, result = costs.profile(self.model, ids, cuts)
            self.assertIsNone(sys.getprofile())
            expected_hits = 2 * sum(n > 1 for n in cuts[1:])
            self.assertEqual(stats["hit"], expected_hits if active else 0)
            self.assertEqual(stats["fallback"], 2 * len(cuts) - expected_hits if active else 0)
            # Compare with the identical execution mode from a second, fresh cache.
            cache, rows = None, []
            for block in ids.split(cuts, dim=1):
                out = probe._paths(self.model, block.contiguous(), cache)
                cache = out.past_key_values
                rows.append(out.logits)
            self.assertTrue(self.torch.equal(self.torch.cat(rows, dim=1), result))
        self.assertTrue(stats["restored"])
        self.assertEqual(list(result.shape), [batch, 17, 128])
        self.assertFalse(report["performance_evidence"] or report["device_requested"])
        text = json.dumps(report, indent=2)
        self.assertLess(len(text.encode()) * 104, 16 * 1024**2)
        summary = costs.validate(json.loads(text), batch, cuts, active)
        self.assertEqual(summary, report["summary"])
        self.assertEqual(sum(p["wall_ns"] for p in summary["phases"].values()), summary["wall_ns"])
        for part in (summary, summary["last"], *summary["phases"].values()):
            self.assertEqual(sum(part["exclusive_ns"].values()), part["wall_ns"])
            self.assertGreaterEqual(part["exclusive_ns"]["other"], 0)
        return report

    def test_seeded_and_native_paths_are_distinct(self):
        for active in (False, True):
            row = self.observe(active, 1, CUTS)
            self.assertEqual(
                [s["phase"] for s in row["steps"]],
                ["initial", "continuation", "continuation", "decode"],
            )
            summary = row["summary"]
            calls = summary["calls"]
            for name in ("in_proj_qkvz", "in_proj_ba", "out_proj"):
                self.assertEqual(calls[name], 8)
            self.assertEqual(calls["chunk"], 2 if active else 6)
            self.assertEqual(calls["seeded_chunk"], 4 if active else 0)
            self.assertEqual(calls["recurrent"], 2)
            self.assertEqual(calls["conv1d"], 2 if active else 6)
            self.assertEqual(calls["causal_conv1d_update"], 6 if active else 2)
            self.assertEqual(calls["copy_cache"], 6 if active else 0)
            self.assertEqual(calls["clone_conv"], 4 if active else 0)
            self.assertEqual(calls["check_tensor"], 32 if active else 0)
            for key in ("history_copy", "validation"):
                self.assertEqual(summary["exclusive_ns"][key] > 0, active)
                for phase in ("initial", "decode"):
                    self.assertEqual(summary["phases"][phase]["exclusive_ns"][key], 0)

    def test_single_token_initial_and_last_decode_are_separate(self):
        for batch, cuts in ((5, [7] + [1] * 10), (8, [1] * 17), (16, [2] * 8 + [1])):
            with self.subTest(batch=batch):
                report = self.observe(True, batch, cuts)
                summary = report["summary"]
                self.assertEqual(summary["phases"]["initial"]["calls"]["chunk"], 2)
                self.assertEqual(summary["last"]["calls"]["recurrent"], 2)
                self.assertEqual(summary["last"]["wall_ns"], report["steps"][-1]["wall_ns"])
                self.assertEqual(sum(s["is_last"] for s in report["steps"]), 1)
                self.assertEqual(summary["calls"]["recurrent"], 2 * cuts[1:].count(1))

    def test_replay_rejects_moved_or_missing_events_and_summary_drift(self):
        base = self.observe(True, 1, CUTS)
        for fault in ("overlap", "lost", "layer", "time", "phase", "last", "total", "role"):
            report = deepcopy(base)
            step = report["steps"][1]
            events = step["events"]
            if fault == "overlap":
                events[1]["start_ns"] = events[0]["end_ns"] - 1
            elif fault == "lost":
                events.pop()
            elif fault == "layer":
                events[1]["layer"] = False
            elif fault == "time":
                events[-1]["end_ns"] = step["wall_ns"] + 1
            elif fault == "phase":
                step["phase"] = "decode"
            elif fault == "last":
                step["is_last"] = True
            elif fault == "total":
                report["summary"]["exclusive_ns"]["validation"] += 1
            else:
                report["performance_evidence"] = True
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                costs.validate(report, 1, CUTS, True)
        for binding in ((1, CUTS, False), (1, [7, 7, 2, True], True), (5, CUTS, True)):
            with self.assertRaises(ValueError):
                costs.validate(base, *binding)

    def test_no_profiler_takeover_or_leak_after_exception(self):
        self.assertIsNone(sys.getprofile())

        def observer(*args):
            return None

        try:
            sys.setprofile(observer)
            with self.assertRaisesRegex(ValueError, "already in use"):
                costs.profile(self.model, self.ids[:1], CUTS)
            self.assertIs(sys.getprofile(), observer)
        finally:
            sys.setprofile(None)
        with patch.object(costs, "_paths", side_effect=RuntimeError("aborted")):
            with self.assertRaisesRegex(RuntimeError, "aborted"):
                costs.profile(self.model, self.ids[:1], CUTS)
        self.assertIsNone(sys.getprofile())
        for cuts in ([8, 8], [0, 17], [16, True]):
            with self.assertRaises(ValueError):
                costs.profile(self.model, self.ids[:1], cuts)


if __name__ == "__main__":
    unittest.main()
