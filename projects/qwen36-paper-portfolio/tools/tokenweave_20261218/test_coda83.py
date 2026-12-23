"""Host-only checks of S83. The arithmetic shim is not a Triton compiler."""
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


SOURCE = Path(__file__).with_name("coda83.py").read_text(encoding="utf-8")
PRIMARY = "TILE = (64, 64, 64)"
DIV = "USE_DIV = True"


def compile_host(src=SOURCE):
    triton = ModuleType("triton")
    lang = triton.language = ModuleType("triton.language")
    lang.constexpr = object()
    triton.jit = lambda fn: fn
    triton.cdiv = lambda m, n: (m + n - 1) // n
    mod = ModuleType("host83")
    with patch.dict(sys.modules, {"triton": triton, "triton.language": lang}):
        exec(compile(src, "coda83.py", "exec"), vars(mod))
    return mod


class Buffer:
    def __init__(self, m, n):
        self.shape = (m, n)
        self.dtype = "bf16"
        self.device = SimpleNamespace(type="npu", index=0)
        self.fmt = 2
        self.contiguous = True
        self.alloc = []

    def dim(self):
        return len(self.shape)

    def is_contiguous(self):
        return self.contiguous

    def new_empty(self, shape):
        self.alloc.append(shape)
        return Buffer(*shape)


class Grid:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        return lambda *args: self.calls.append((grid, args))


def inputs():
    return Buffer(2346, 5120), Buffer(8704, 5120)


class Contract(unittest.TestCase):
    def setUp(self):
        env = patch.dict(sys.modules, {"torch": SimpleNamespace(bfloat16="bf16"),
                         "torch_npu": SimpleNamespace(get_npu_format=lambda a: a.fmt)})
        env.start()
        self.addCleanup(env.stop)

    def test_isolated_sources_and_timed_abi(self):
        self.assertEqual(SOURCE.count(PRIMARY), 1)
        self.assertEqual(SOURCE.count(DIV), 1)
        for bm in (32, 64, 128):
            for div in (True, False):
                mod = compile_host(SOURCE.replace(PRIMARY, f"TILE = ({bm}, 64, 64)")
                                   .replace(DIV, f"USE_DIV = {div}"))
                spy = mod._gate_up83 = Grid()
                x, w = inputs()
                out = mod.linear(x, w)
                self.assertEqual(x.alloc, [(2346, 4352)])
                pre, act = mod.probe(x, w)
                self.assertEqual(x.alloc, [(2346, 4352)] * 2 + [(2346, 8704)])
                self.assertEqual(len(spy.calls), 2)
                for (grid, args), outputs, save in zip(spy.calls, ((out, out), (act, pre)),
                                                        (False, True)):
                    self.assertEqual(grid, (((2346+bm-1)//bm)*68,))
                    self.assertEqual(args[:4], (x, w, *outputs))
                    self.assertEqual(args[4:], (2346, 4352, 5120, bm, 64, 64, div, save))

    def test_invalid_layout_rejected_before_launch(self):
        mod = compile_host()
        spy = mod._gate_up83 = Grid()
        for idx, key, value in ((0, "shape", (0, 5120)), (0, "shape", (3, 5119)),
                                (0, "shape", (2**19, 5120)), (1, "shape", (8702, 5120)),
                                (1, "dtype", "fp16"), (1, "contiguous", False),
                                (1, "fmt", 29), (0, "fmt", 29),
                                (1, "device", SimpleNamespace(type="npu", index=1)),
                                (0, "device", SimpleNamespace(type="cpu"))):
            with self.subTest(field=key, index=idx, value=value):
                x, w = inputs()
                setattr((x, w)[idx], key, value)
                with self.assertRaises(ValueError):
                    mod.linear(x, w)
                self.assertFalse(x.alloc)
        self.assertFalse(spy.calls)


def bf16(x):
    # Round finite binary32 to the nearest BF16, ties to even.
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view(np.float32)


class Tile(np.ndarray):
    def to(self, dtype):
        return (bf16(self) if dtype == "bf16" else np.asarray(self, dtype=dtype)).view(Tile)


class Ptr:
    def __init__(self, buf, idx=0):
        self.buf, self.idx = buf, idx

    def __add__(self, idx):
        return Ptr(self.buf, self.idx + idx)


def arith(lang, x, w, out, pre):
    # Exercise the actual Python body with compact test geometry. Access only
    # masked-in addresses. Detect wraparound, duplicate writes and split K.
    positions = []
    written = [np.zeros(a.size, np.int32) for a in (out, pre)]

    def load(ptr, mask=None, other=None):
        idx = ptr.idx
        ok = np.ones(idx.shape, bool) if mask is None else np.broadcast_to(mask, idx.shape)
        if ptr.buf is x:
            positions.append(int(idx[0, 0] % x.shape[1]))
        assert ptr.buf is x or ptr.buf is w
        assert np.all(idx[ok] >= 0)
        val = np.full(idx.shape, 0 if other is None else other, dtype=np.float32)
        val[ok] = ptr.buf.reshape(-1)[idx[ok]]
        return val.view(Tile)

    def store(ptr, val, mask):
        idx = ptr.idx
        ok = np.broadcast_to(mask, idx.shape)
        assert ptr.buf is out or ptr.buf is pre
        assert np.all(idx[ok] >= 0)
        ptr.buf.reshape(-1)[idx[ok]] = val[ok]
        np.add.at(written[int(ptr.buf is pre)], idx[ok], 1)

    lang.float32, lang.bfloat16 = np.float32, "bf16"
    lang.arange, lang.trans, lang.exp = np.arange, np.transpose, np.exp
    lang.zeros = lambda shape, dtype: np.zeros(shape, dtype=dtype).view(Tile)
    lang.dot = lambda a, b, acc: (a @ b + acc).view(Tile)
    lang.load, lang.store = load, store
    return positions, written


class SimulatedTiles(unittest.TestCase):
    def test_both_epilogues_and_ragged_last_tile(self):
        m, n, k = 67, 128, 192
        rng = np.random.default_rng(83)
        # Exact products of dyadic BF16 values. Dot sums fit in FP32.
        x = rng.integers(-33, 34, size=(m, k)).astype(np.float32) / 64
        w = rng.integers(-25, 26, size=(2*n, k)).astype(np.float32) / 64
        ref = x @ w.T
        gates, ups = np.split(bf16(ref), 2, axis=1)
        den = 1.0 + np.exp(-gates)
        mod = compile_host()
        for bm in (32, 64):
            for div in (True, False):
                silu = gates/den if div else gates*(1.0/den)
                expected = bf16(silu*ups)
                self.assertTrue(np.any(expected != bf16(silu*ref[:, n:])))
                self.assertTrue(np.any(expected != bf16(bf16(silu)*ups)))
                for save in (True, False):
                    with self.subTest(bm=bm, div=div, probe=save):
                        out = np.full((m, n), np.nan, np.float32)
                        pre = np.full((m, 2*n), np.nan, np.float32)
                        visits, writes = arith(mod.tl, x, w, out, pre)
                        programs = ((m+bm-1)//bm)*(n//64)
                        for pid in range(programs):
                            mod.tl.program_id = lambda axis: pid
                            mod._gate_up83(Ptr(x), Ptr(w), Ptr(out), Ptr(pre if save else out),
                                           m, n, k, bm, 64, 64, div, save)
                        self.assertEqual(visits, [0, 64, 128]*programs)
                        self.assertTrue(np.all(writes[0] == 1))
                        self.assertTrue(np.all(writes[1] == int(save)))
                        np.testing.assert_array_equal(out.view(np.uint32), expected.view(np.uint32))
                        if save:
                            np.testing.assert_array_equal(pre.view(np.uint32), bf16(ref).view(np.uint32))
                        else:
                            self.assertTrue(np.isnan(pre).all())


if __name__ == "__main__":
    unittest.main()
