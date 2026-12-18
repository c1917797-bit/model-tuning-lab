"""CPU FX stand-in with the same operator lookups as generated npugraph_ex."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS

import torch

import q38_compiled as fx


def generated(*args, node_info=None, is_capturing=False):
    x, n, a, b = args
    norm = torch.ops._C_ascend.npu_gemma_rms_norm.default(x, n)
    q = torch.ops.vllm.unquantized_gemm.default(norm[0], a)
    k = torch.ops.vllm.unquantized_gemm.default(norm[0], b, None)
    return torch.ops.vllm.qwen_gdn_attention_core(q, k), norm


class Graph:
    config = {"force_eager": True}
    fx_forward = staticmethod(generated)

    def fx_run_eagerly(self, *args, **kw):
        return self.fx_forward(*args, **kw)


class FxChecks(unittest.TestCase):
    def setUp(self):
        self.cache = {}
        self.record = {}
        self.calls = []
        self.native = []
        self.changed = False
        self.shape = {fx.NORM: (4,), fx.QKVZ: (3, 4), fx.BA: (2, 4)}
        self.mods = {name:NS(weight=torch.ones(size, dtype=torch.bfloat16)) for name, size in self.shape.items()}
        self.x = torch.arange(514*4).reshape(514,4).remainder(5).bfloat16()
        self.graph = Graph()
        self.old = Graph.fx_run_eagerly
        self.addCleanup(patch.stopall)
        patch.object(fx, "SHAPES", self.shape).start()
        patch.object(torch, "npu", NS(is_current_stream_capturing=lambda:False), create=True).start()

        def norm(t, w):
            self.calls.append(("norm", len(t)))
            return t*w, t.float().sum(-1, keepdim=True)

        def gemm(t, w, bias=None):
            self.calls.append((len(w), len(t)))
            y = t@w.T
            self.native.append(y)
            if self.changed and len(t) == 258 and len(w) == 3:
                y[0,0] += 5
            return y

        patch.object(torch.ops._C_ascend, "npu_gemma_rms_norm", NS(default=norm), create=True).start()
        patch.object(torch.ops.vllm, "unquantized_gemm", NS(default=gemm), create=True).start()
        patch.object(torch.ops.vllm, "qwen_gdn_attention_core", lambda q,k:(q,k), create=True).start()

    def frame(self, callback=None):
        def run():
            return self.graph.fx_run_eagerly(self.x, *(m.weight for m in self.mods.values()))
        self.calls.clear()
        self.native.clear()
        self.record = {}
        return fx._qualify(self.mods, self.cache, [2], len(self.x), callback or run, Graph, self.record)

    def test_build_serve_and_aux_preserved(self):
        _, status = self.frame()
        self.assertEqual(set(status.values()), {"build"})
        ((q,k), (x, aux)), status = self.frame()
        self.assertEqual(set(status.values()), {"served_exact"})
        self.assertEqual(self.calls, [("norm",514), ("norm",258), (3,514), (3,258), (2,514), (2,258)])
        self.assertTrue(torch.equal(self.x, x))
        self.assertTrue(torch.equal(aux, self.x.float().sum(-1, keepdim=True)))
        self.assertTrue(torch.equal(q, self.native[0]) and torch.equal(k, self.native[2]))
        self.assertNotEqual(q.data_ptr(), self.native[0].data_ptr())
        self.assertIs(Graph.fx_run_eagerly, self.old)
        self.assertIs(generated.__globals__["torch"], torch)
        self.assertEqual([o["bound"] for o in self.record["calls"]], list(self.shape))

    def test_mismatch_serves_native_for_one_projection(self):
        self.frame()
        self.changed = True
        ((q,k), _), status = self.frame()
        self.assertEqual(status[fx.QKVZ], "frame_mismatch")
        self.assertEqual(status[fx.BA], "served_exact")
        self.assertIs(q, self.native[0])

    def test_stale_input_rejected(self):
        self.frame()
        self.x[4,0] += 1
        self.assertEqual(set(self.frame()[1].values()), {"input_mismatch"})

    def test_same_shape_unrelated_weight_rejected(self):
        def run():
            return self.graph.fx_run_eagerly(self.x, *(m.weight.clone() for m in self.mods.values()))
        with self.assertRaisesRegex(RuntimeError, "missing FX"):
            self.frame(run)
        self.assertTrue(self.record["calls"])
        self.assertFalse(self.cache)
        self.assertIs(Graph.fx_run_eagerly, self.old)

    def test_graph_failure_keeps_no_publication(self):
        def run():
            self.graph.fx_run_eagerly(self.x, *(m.weight for m in self.mods.values()))
            raise ValueError("later failure")
        with self.assertRaisesRegex(ValueError, "later"):
            self.frame(run)
        self.assertFalse(self.cache)
        self.assertIs(Graph.fx_run_eagerly, self.old)

    def test_capture_blocked(self):
        with patch.object(torch.npu, "is_current_stream_capturing", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "unsafe FX"):
                self.frame()
        self.assertFalse(self.cache)
        self.assertIs(Graph.fx_run_eagerly, self.old)


if __name__ == "__main__":
    unittest.main()
