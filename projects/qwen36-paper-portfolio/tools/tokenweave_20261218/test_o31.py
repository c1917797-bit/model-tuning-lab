"""Host-only checks of O replay source, packed layout and paired verdict."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import o31 as m


class Impl:
    @staticmethod
    def invoke(x, w, y, *, group):
        y.copy_(torch.nn.functional.linear(x, w))
        return y


class OTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_registered_shards(self):
        self.assertEqual(m.selected(False), ((17, 3, 7184), (48, 19, 7722)))
        self.assertEqual(m.selected(True), m.frame.FRAMES)
        for (_, layer, n), widths in zip(m.selected(True), (
                (2304, 2304, 2576), (2304, 2304, 2592),
                (2688, 2688, 2346), (2304, 2304, 2610))):
            shapes = m.frame.tw_inputs.shapes(n, layer)
            self.assertEqual(shapes["x"], [n, 1536])
            self.assertEqual(shapes["wo"], [5120, 1536])
            self.assertEqual(shapes["o"], [n, 5120])
            x = (torch.arange(n*4).reshape(n, 4) % 97).to(m.BF)
            w = torch.eye(4, dtype=m.BF)
            rows, sels, targets = m.layout(x, x)
            self.assertEqual(tuple(map(len, sels)), widths)
            self.assertEqual(len(torch.unique(torch.cat(rows))), n)
            self.assertTrue(m.probe(x, w, sels, targets, rows)["exact"])
            for g in m.GROUPS:
                self.assertTrue(m.probe(x, w, sels, targets, rows, Impl, g)["exact"])

    def test_signed_zero_located_and_missing_write(self):
        x = torch.zeros((7184, 4), dtype=m.BF)
        rows, sel, y = m.layout(x, x)
        w = torch.eye(4, dtype=m.BF)
        class Zero:
            @staticmethod
            def invoke(x, w, y, *, group):
                y.zero_()
                y[11, 3] = -0.0
                return y
        wrong = m.probe(x, w, sel, y, rows, Zero, 4)
        self.assertFalse(wrong["exact"])
        self.assertEqual(wrong["pieces"][1]["first"],
                         dict(piece_row=11, logical_row=int(rows[1][11]), column=3))
        class Missing:
            @staticmethod
            def invoke(x, w, y, *, group):
                return y
        missing = m.probe(x, w, sel, y, rows, Missing, 4)
        self.assertFalse(missing["exact"])
        self.assertFalse(missing["pieces"][2]["finite"])

    def test_output_guard(self):
        x = torch.zeros((7200, 4), dtype=m.BF)
        rows, sel, targets = m.layout(x, x)
        class Spill:
            @staticmethod
            def invoke(x, w, y, *, group):
                y.zero_()
                y.as_strided((1, 4), (4, 1), storage_offset=0).zero_()
                return y
        with self.assertRaisesRegex(RuntimeError, "guard"):
            m.probe(x, torch.eye(4, dtype=m.BF), sel, targets, rows, Spill, 4)

    def test_two_clock_gate(self):
        def pair(i):
            return dict(order="AB" if i%2 == 0 else "BA",
                        A=dict(device_ms=1.6, wall_ms=2, peak=100),
                        B=dict(device_ms=1.3, wall_ms=1.7, peak=100))
        p = [pair(i) for i in range(12)]
        self.assertTrue(m.summarize(p)["eligible"])
        p[7]["B"]["peak"] = 101
        self.assertFalse(m.summarize(p)["eligible"])
        p[7] = pair(7)
        for r in p[1::2]:
            r["B"]["device_ms"] = 1.65
        self.assertFalse(m.summarize(p)["eligible"])
        for r in p:
            r["B"]["device_ms"] = 1.34
        self.assertFalse(m.summarize(p)["eligible"])
        p[1]["order"] = "AB"
        with self.assertRaisesRegex(RuntimeError, "schedule"):
            m.summarize(p)

    def test_refuse_unbound_kernel(self):
        with TemporaryDirectory() as root:
            (Path(root)/"xy_linear30.py").write_text("raise AssertionError()")
            with patch.dict(os.environ, NK31=root):
                with self.assertRaisesRegex(RuntimeError, "source changed"):
                    m.kernel()

    def test_reject_wrong_step(self):
        with self.assertRaisesRegex(RuntimeError, "geometry"):
            m.read(Path("."), 0, dict(step=17, layer=2, rows=7184, native_agrees=True))


if __name__ == "__main__":
    unittest.main()
