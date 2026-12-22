"""CPU contract tests only. No synthetic data count as NPU evidence."""
from hashlib import sha256
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import cross26
import tri21_flow
import tw_stream
import xy_frame30 as adapter


class FrameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        # Compare our independent mapping to the actual parent's source.
        env = dict(reference=tw_stream)
        exec(tri21_flow.LAYOUT + cross26.BOUND, env)
        cls.parent = SimpleNamespace(**env)

    def test_exact_parent_geometry(self):
        for (step, layer, n), widths in zip(adapter.FRAMES, (
                (2304, 2304, 2576), (2304, 2304, 2592),
                (2688, 2688, 2346), (2304, 2304, 2610))):
            with self.subTest(step=step):
                k, order, spans = adapter._layout(n)
                indices, inverse = self.parent.permutations(n, k)
                self.assertEqual(indices, order)
                self.assertEqual([indices[i] for i in inverse], list(range(n)))
                self.assertEqual(len(spans), 36)
                self.assertEqual(tuple(spans), self.parent._cross_runs(n, k))
                self.assertEqual((k, k, n-2*k), widths)
                self.assertEqual(adapter.tw_inputs.shapes(n, layer)["wq"],
                                 [3584 if step in (35, 55) else 4096, 5120])

    def test_projection_and_scatter_direction(self):
        for step, _, n in adapter.FRAMES:
            with self.subTest(step=step):
                data = torch.arange(n * 4).reshape(n, 4)
                x = (data % torch.tensor([101, 103, 107, 109])).bfloat16()
                w = torch.eye(4, dtype=torch.bfloat16)[:3]
                xs, mapping, spans = adapter._pack(x)
                self.assertTrue(all(y.is_contiguous() and not y.storage_offset() for y in xs))
                self.assertTrue(torch.equal(torch.cat(xs), x[mapping]))
                ref = adapter._parent(xs, w, spans)
                expected = x[:, :3].contiguous()
                adapter._same(ref, expected, "native")
                packed = [torch.nn.functional.linear(y, w) for y in xs]
                self.assertTrue(torch.equal(self.parent._cross_merge(torch, packed, spans), ref))
                dst = torch.full_like(ref, torch.nan)
                dst[mapping] = torch.cat(packed)
                adapter._same(dst, ref, "scattered")
                self.assertFalse(torch.equal(torch.cat(packed)[mapping], expected))

    def test_signed_zero_dtype_and_nonfinite(self):
        zeros = torch.zeros(3, dtype=torch.bfloat16)
        nan = torch.full_like(zeros, torch.nan)
        for a, b in ((zeros, -zeros), (zeros, zeros.float()), (nan, nan),
                     (zeros[:2], zeros), (zeros, torch.ones_like(zeros))):
            with self.assertRaises(RuntimeError):
                adapter._same(a, b, "must fail")

    def test_unknown_height(self):
        for n in (574, 7183, 7700, 8064):
            with self.assertRaisesRegex(RuntimeError, "unknown"):
                adapter._layout(n)

    def test_digest_and_shape(self):
        with tempfile.TemporaryDirectory() as d:
            data = torch.arange(24, dtype=torch.bfloat16).reshape(6, 4)
            buf = data.view(torch.int16).numpy().tobytes()
            path = Path(d) / "17-norm2.bin"
            path.write_bytes(buf)
            info = dict(shape=[6, 4], sha256=sha256(buf).hexdigest())
            # File mode semantics on Windows differ from the Linux owner.
            with patch.object(adapter.tw_inputs, "raw", return_value=path):
                def read(shape=(6, 4)):
                    return adapter._read(Path(d), 17, "norm2", info, shape)
                adapter._same(read(), data, "read")
                with self.assertRaisesRegex(RuntimeError, "shape"):
                    read((4, 6))
                path.write_bytes(bytes(len(buf)))
                with self.assertRaisesRegex(RuntimeError, "changed"):
                    read()

    def test_metadata_drift_before_loading(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / adapter.tw_inputs.PLUGIN / "rank-0"
            path.mkdir(parents=True)
            (path / "17.json").write_text("{}")
            f = dict(step=17, layer=3, rows=7184, metadata=["0"*64])
            with patch.object(adapter.tw_inputs, "private"), self.assertRaisesRegex(
                    RuntimeError, "metadata"):
                adapter._project(d, f, torch.device("cpu"), None)


if __name__ == "__main__":
    unittest.main()
