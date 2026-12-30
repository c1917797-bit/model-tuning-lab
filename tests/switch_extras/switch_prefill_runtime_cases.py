"""Numerical and rollback checks on an isolated random Qwen3Next CPU model."""

import importlib.metadata
from itertools import accumulate
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


CUTS = ((1, 2, 7, 5, 2), (2, 5, 3, 6, 1), (3, 4, 4, 3, 3), (4, 6, 1, 6), (8, 8, 1))


class PrefillRuntime(unittest.TestCase):
    def test_continuation_and_instance_rollback(self):
        try:
            if importlib.metadata.version("transformers") != "4.57.6":
                self.skipTest("requires the reviewed Qwen3Next module")
            import torch
        except (importlib.metadata.PackageNotFoundError, ModuleNotFoundError):
            self.skipTest("optional local model dependency unavailable")
        if not torch.__version__.endswith("+cpu"):
            self.skipTest("requires a CPU build")

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        scripts = Path(__file__).resolve().parents[2] / "scripts"
        with (
            patch.object(sys, "path", [str(scripts), *sys.path]),
            tempfile.TemporaryDirectory() as work,
            torch.random.fork_rng(devices=[]),
            torch.device("cpu"),
            torch.inference_mode(),
        ):
            import switch_prefill_probe as probe
            from switch_prefill_runtime import installed

            torch.random.default_generator.manual_seed(719)
            base = SimpleNamespace(vocab_size=128, hidden_size=32, intermediate_size=64)
            _, model = probe.target(Path(work), base)
            identity = probe.weights(model)
            targets = [model.model.layers[i].linear_attn for i in (0, 2)]
            original = [layer.forward for layer in targets]
            ends = sorted({n for cuts in CUTS for n in accumulate(cuts)})
            for batch in (1, 5, 8, 16):
                ids = (torch.arange(batch * 17).reshape(batch, 17) * 13 + 7) % base.vocab_size
                # All oracles run before installation, with no incoming cache.
                refs = {n: probe._observe(model, ids[:, :n], None)[:4] for n in ends}
                native = probe._compare(model, ids, CUTS[0], refs)
                self.assertEqual(native["first_bad_prefix"], 3)
                self.assertGreater(native["steps"][1]["cache_max_abs"]["0.conv"], 1e-5)
                marks = []
                with installed(iter(targets), marks.append, model=model):
                    for cuts in CUTS:
                        with self.subTest(batch=batch, cuts=cuts):
                            marks.clear()
                            row = probe._compare(model, ids, cuts, refs)
                            self.check_steps(batch, cuts, row, marks)
                self.assertEqual([layer.forward for layer in targets], original)
                self.assertEqual(probe.weights(model), identity)
                marks.clear()
                self.assertEqual(probe._compare(model, ids, CUTS[0], refs), native)
                self.assertEqual(marks, [])

            with self.assertRaisesRegex(RuntimeError, "forced exit"):
                with installed(targets, marks.append, model=model):
                    probe._compare(model, ids, CUTS[-1], refs)
                    self.assertIn("hit", marks)
                    raise RuntimeError("forced exit")
            for layer, forward in zip(targets, original):
                self.assertEqual(layer.forward, forward)
                self.assertNotIn("forward", vars(layer))
            self.assertEqual(probe.weights(model), identity)
            marks.clear()
            self.assertEqual(probe._compare(model, ids, CUTS[0], refs), native)
            self.assertEqual(marks, [])

            def reject_last(tag):
                marks.append(tag)
                if marks.count("hit") == 2:
                    raise RuntimeError("last layer rejected")

            # A failure after KV append must leave all six caller tensors intact.
            with installed(targets, reject_last, model=model):
                entry = model.forward
                *_, before, cache = probe._observe(model, ids[:, :8], None)
                with self.assertRaisesRegex(RuntimeError, "last layer rejected"):
                    probe._observe(model, ids[:, 8:16], cache)
                self.assertEqual(cache.get_seq_length(), 8)
                for index, kind in enumerate(model.config.layer_types):
                    for key, value in probe._cached(cache, index, kind).items():
                        self.assertTrue(torch.equal(before[f"{index}.{key}"], value))
            self.assertNotIn("forward", vars(model))
            with self.assertRaisesRegex(ValueError, "inactive"):
                entry(input_ids=ids, use_cache=True)

    def check_steps(self, batch, cuts, row, marks):
        self.assertEqual([step["prefix"] for step in row["steps"]], list(accumulate(cuts)))
        for i, (width, step) in enumerate(zip(cuts, row["steps"])):
            expected = "hit" if i and width > 1 else "fallback"
            self.assertEqual(marks[2 * i : 2 * i + 2], [expected] * 2)
            self.assertEqual(step["layer_inputs"], [[batch, width, 32]] * 3)
            self.assertEqual(len(step["layer_max_abs"]), 3)
            self.assertEqual(len(step["cache_max_abs"]), 6)
            self.assertLessEqual(max(step["layer_max_abs"]), 1e-5)
            self.assertLessEqual(max(step["cache_max_abs"].values()), 1e-5)
            self.assertLessEqual(step["max_logit_delta"], 1e-5)
            self.assertEqual(step["top1_changes"], 0)
        self.assertEqual(len(marks), 2 * len(cuts))
        self.assertTrue(row["aligned"])
