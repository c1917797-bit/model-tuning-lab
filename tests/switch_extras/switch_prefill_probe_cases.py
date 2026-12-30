"""Reconcile CPU-only prefill state observations with the actual decoder calls."""

import importlib.metadata
from itertools import accumulate
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


class PrefillProbe(unittest.TestCase):
    def test_prefill_boundaries(self):
        try:
            if importlib.metadata.version("transformers") != "4.57.6":
                self.skipTest("requires the reviewed Qwen3Next module")
            import torch
        except (importlib.metadata.PackageNotFoundError, ModuleNotFoundError):
            self.skipTest("optional local model dependency unavailable")
        if not torch.__version__.endswith("+cpu"):
            self.skipTest("requires a CPU build")

        scripts = Path(__file__).resolve().parents[2] / "scripts"
        with patch.object(sys, "path", [str(scripts), *sys.path]):
            from switch_prefill_probe import run

            result = run()
        self.assertEqual(result["decision"], "review_prefill_state")
        for key in ("device_requested", "performance_evidence", "deployment_permitted"):
            self.assertIs(result[key], False)
        cuts = ([8, 8, 1], [16, 1], [8] + [1] * 9)
        rows = result["rows"]
        self.assertCountEqual(
            [(r["batch"], r["cuts"]) for r in rows],
            [(b, c) for b in (1, 5, 8, 16) for c in cuts],
        )
        for row in rows:
            with self.subTest(batch=row["batch"], cuts=row["cuts"]):
                self.check_row(row)
        self.assertGreater(sum(r["top1_changes"] for r in rows if r["cuts"] == cuts[0]), 0)

    def check_row(self, row):
        batch, cuts, steps = row["batch"], row["cuts"], row["steps"]
        self.assertEqual([s["width"] for s in steps], cuts)
        self.assertEqual([s["prefix"] for s in steps], list(accumulate(cuts)))
        self.assertIs(steps[0]["aligned"], True)
        keys = {"0.conv", "0.recurrent", "1.key", "1.value", "2.conv", "2.recurrent"}
        for step in steps:
            self.assertEqual(step["layer_inputs"], [[batch, step["width"], 32]] * 3)
            cache = step["cache_max_abs"]
            self.assertEqual(set(cache), keys)
            self.assertEqual(len(step["layer_max_abs"]), 3)
            errors = [*cache.values(), *step["layer_max_abs"], step["max_logit_delta"]]
            self.assertTrue(all(math.isfinite(x) and x >= 0 for x in errors))
            changes = step["top1_changes"]
            self.assertIs(type(changes), int)
            self.assertTrue(0 <= changes <= batch * step["width"])
            self.assertIs(step["aligned"], max(errors) <= 1e-5 and changes == 0)
        first = next((s for s in steps if not s["aligned"]), None)
        self.assertEqual(row["first_bad_prefix"], first["prefix"] if first else None)
        self.assertIs(row["aligned"], first is None)
        self.assertEqual(row["top1_changes"], sum(s["top1_changes"] for s in steps))
        self.assertEqual(row["max_logit_delta"], max(s["max_logit_delta"] for s in steps))
        if cuts == [8, 8, 1]:
            self.assertEqual(row["first_bad_prefix"], 16)
            self.assertGreater(max(first["cache_max_abs"].values()), 1e-5)
        else:
            self.assertIsNone(first)
