"""Single-step CPU graph verification over consecutive, independently tracked states."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    import switch_delta as delta
finally:
    sys.path.pop(0)


class DeltaTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_batch_16_and_tail(self):
        previous = torch.get_num_threads()
        for width, tile in [(8, 8), (9, 16), (1, 8)]:
            path = self.root / str(width)
            report = delta.generate_verify(path, width=width)
            self.assertEqual(torch.get_num_threads(), previous)
            self.assertEqual(report, json.loads((path / "manifest.json").read_bytes()))
            raw = (path / "delta_kernel.py").read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), report["kernel_sha256"])
            self.assertEqual((report["batch"], report["block"]), (16, tile))
            self.assertEqual(set(report["results"]), {"step", "addcmul_step"})
            self.assertTrue(report["intentional_corruption_rejected"])
            for state in report["results"].values():
                self.assertEqual(state["checks"], 24)
            self.assertFalse(
                report["device_compiled"]
                or report["device_requested"]
                or report["deployment_permitted"]
            )
            with self.assertRaises(FileExistsError):
                delta.generate_verify(path, width=width)

    def test_shape_and_layout_negatives(self):
        for batch, width in [(True, 8), (16, 0), (16, 65), (65, 8)]:
            with self.assertRaisesRegex(ValueError, "unsupported"):
                delta.generate_verify(self.root / "bad", batch=batch, width=width)
        valid = [
            torch.ones(shape, device="cpu", dtype=torch.float32)
            for shape in [(2, 3, 3), (2, 3), (2, 3), (2, 3), (2, 1, 1), (2, 1)]
        ]
        delta._check_shapes(valid, 2, 3)
        for replacement in (
            valid[0].double(),
            valid[0][:, :, :1],
            valid[0].transpose(1, 2),
            torch._neg_view(valid[0]),
            valid[0] * float("nan"),
            valid[0].clone().requires_grad_(),
        ):
            with self.assertRaises(ValueError):
                delta._check_shapes([replacement, *valid[1:]], 2, 3)

    def test_oracle_detects_using_pre_update_state(self):
        q = torch.tensor([[1.0, 0.0]], device="cpu")
        prior = torch.zeros((1, 2, 2), device="cpu")
        args = (
            q,
            q,
            torch.tensor([[2.0, 3.0]], device="cpu"),
            torch.ones(1, 1, 1, device="cpu"),
            torch.ones(1, 1, device="cpu"),
        )
        state, output = delta._oracle(prior.numpy().astype(np.float64), args)
        np.testing.assert_array_equal(output, [[2, 3]])
        for bad, expected in [(prior, state), (torch.bmm(q[:, None], prior)[:, 0], output)]:
            with self.assertRaisesRegex(ValueError, "mismatch"):
                delta._error(bad, expected)


if __name__ == "__main__":
    unittest.main()
