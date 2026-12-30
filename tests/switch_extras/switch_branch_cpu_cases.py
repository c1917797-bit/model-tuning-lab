"""Isolate the unaffected branch in a tiny CPU-only Qwen3Next decoder."""

from copy import deepcopy
import importlib.metadata
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    from switch_hybrid_cpu import target
finally:
    sys.path.pop(0)


class BranchExecution(unittest.TestCase):
    def test_isolated_branch_after_changing_the_other_projection(self):
        try:
            if importlib.metadata.version("transformers") != "4.57.6":
                self.skipTest("requires the reviewed Qwen3Next module")
            import torch
        except (importlib.metadata.PackageNotFoundError, ModuleNotFoundError):
            self.skipTest("optional local model dependency unavailable")
        # Wheel metadata can omit the local build suffix on Windows.
        if not torch.__version__.endswith("+cpu"):
            self.skipTest("requires a CPU build")

        rng = torch.random.default_generator
        self.addCleanup(rng.set_state, rng.get_state())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        rng.manual_seed(719)
        base = SimpleNamespace(vocab_size=128, hidden_size=32, intermediate_size=64)
        with tempfile.TemporaryDirectory() as work, torch.device("cpu"), torch.inference_mode():
            cfg, ref = target(Path(work), base)
            for field, value, index, name, changed in (
                ("linear_conv_kernel_dim", 5, 1, "self_attn", "0.linear_attn.conv1d.weight"),
                ("num_key_value_heads", 1, 0, "linear_attn", "1.self_attn.k_proj.weight"),
            ):
                variant = deepcopy(cfg)
                setattr(variant, field, value)
                other = type(ref)(variant).eval()
                sizes = [
                    dict(model.model.layers.named_parameters())[changed].shape
                    for model in (ref, other)
                ]
                self.assertNotEqual(*sizes)
                left = getattr(ref.model.layers[index], name)
                right = getattr(other.model.layers[index], name)
                right.load_state_dict(left.state_dict(), strict=True)
                for batch in (1, 5, 8, 16):
                    for length in (1, 7, 17):
                        with self.subTest(field=field, batch=batch, length=length):
                            x = torch.randn(batch, length, cfg.hidden_size)
                            a = self.project(torch, ref, left, x.clone(), name)
                            b = self.project(torch, other, right, x.clone(), name)
                            self.assertEqual(a.shape, x.shape)
                            self.assertTrue(torch.isfinite(a).all() and torch.count_nonzero(a))
                            self.assertTrue(torch.equal(a, b))

    @staticmethod
    def project(torch, model, layer, x, name):
        if name == "linear_attn":
            return layer(x)
        length = x.shape[1]
        positions = torch.arange(length).unsqueeze(0)
        embedding = model.model.rotary_emb(x, positions)
        mask = torch.full((1, 1, length, length), float("-inf")).triu(1)
        return layer(x, embedding, mask)[0]


if __name__ == "__main__":
    unittest.main()
