"""Local contract fixtures, no real device or HCCL calls."""
from copy import deepcopy
from types import FunctionType, SimpleNamespace as NS
import unittest

import numpy as np
import torch

import audit_tw as audit
import tw_capture as capture
import tw_replay as replay


def fx(x, w1, w2):
    a = torch.ops.vllm.unquantized_gemm.default(x, w1)
    b = torch.ops.vllm.all_reduce.default(a, "tp:0")
    c = torch.ops.vllm.unquantized_gemm(b, w2)
    return torch.ops.vllm.all_reduce(c, "tp:0")


class Cases(unittest.TestCase):
    def test_native_results_and_no_extra_collective(self):
        calls = []

        def gemm(x, _):
            return x.clone()

        def reduce(x, group):
            calls.append(group)
            return x.add_(1)

        gemm.default = gemm
        reduce.default = reduce
        fake = NS(ops=NS(vllm=NS(unquantized_gemm=gemm, all_reduce=reduce)))
        fn = FunctionType(fx.__code__, {"torch": fake})
        real = NS(bfloat16=torch.bfloat16, int16=torch.int16,
                  npu=NS(is_current_stream_capturing=lambda: False))

        class Graph:
            config = {"force_eager": True}

            def fx_run_eagerly(self, *args):
                return self.fx_forward(*args)

        g = Graph()
        g.fx_forward = fn
        native = Graph.fx_run_eagerly
        w1, w2 = torch.ones(3), torch.ones(2)
        x = torch.zeros((4, 5120), dtype=torch.bfloat16)
        probe = capture.Capture({w1.data_ptr(): "o_proj", w2.data_ptr(): "down_proj"}, 4, real)
        result = probe.run(Graph, lambda: g.fx_run_eagerly(x, w1, w2))
        self.assertIs(Graph.fx_run_eagerly, native)
        self.assertIs(g.fx_forward, fn)
        self.assertEqual(calls, ["tp:0", "tp:0"])
        self.assertTrue(torch.all(result == 2))
        self.assertEqual(len(probe.calls), 2)
        for i, (role, seq, group, before, after) in enumerate(probe.calls):
            self.assertEqual((role, seq, group), (capture.ROLES[i], i+1, "tp:0"))
            self.assertTrue(torch.all(before.view(torch.bfloat16) == i))
            self.assertTrue(torch.all(after.view(torch.bfloat16) == i+1))
        with self.assertRaisesRegex(ValueError, "original failed"):
            probe.run(Graph, lambda: (_ for _ in ()).throw(ValueError("original failed")))
        self.assertIs(Graph.fx_run_eagerly, native)

    def test_split_direction_fixed_calls_and_signed_zero(self):
        x = np.zeros((7200, 3), dtype=np.int16)
        shapes = []

        def collective(array):
            shapes.append(len(array))
            out = array.copy()
            if len(array) == 3536:
                out[0, 0] = -32768  # BF16 -0
            return out

        result = replay.evaluate(x, x, collective)
        self.assertEqual(shapes, [7200, 7200, 3600, 3600, 3664, 3536, 3728, 3472,
                                  3792, 3408, 3856, 3344, 4112, 3088])
        self.assertEqual(result[3], dict(cut=3664, bad=1, first=3664*3))
        self.assertEqual([x["cut"] for x in result[2:]], audit.splits(len(x)))

    def test_decisions(self):
        def role():
            return [dict(cut=cut, bad=0, first=None) for cut in [None, None]+audit.splits(7200)]
        frame = dict(rows=7200, native_agrees=True, step=35)
        spec = dict(frames=[frame])
        reports = [dict(frames=[dict(o_proj=role(), down_proj=role())]) for _ in range(4)]
        self.assertEqual(audit.decide(reports, spec)["status"], "eligible_for_separate_pipeline_test")
        broken = deepcopy(reports)
        broken[2]["frames"][0]["down_proj"].pop()
        with self.assertRaisesRegex(RuntimeError, "omissions"):
            audit.decide(broken, spec)
        for i in range(6):
            reports[i % 4]["frames"][0][audit.ROLES[i % 2]][i+2].update(bad=1, first=7)
        self.assertEqual(audit.decide(reports, spec)["status"], "veto_for_at_least_one_shape")
        reports[1]["frames"][0]["o_proj"][1].update(bad=1, first=0)
        self.assertEqual(audit.decide(reports, spec)["status"], "inconclusive_control")

    def test_rank_and_tp_order(self):
        row = dict(step=17, rank=2, logical=2, physical=4, source="abc", pid=42, layer=3,
                   graphs=["a"], tp="tp:0", env={"HCCL_DETERMINISTIC": "true"}, errors=[],
                   observed=list(audit.ROLES), pre=[1], starts=[32768, 16128], q=[2, 7168],
                   reductions=128, calls=[dict(role=role, index=i+7, group="tp:0")
                                           for i, role in enumerate(audit.ROLES)])
        server = (539, 1, 7168, 1, 2)
        self.assertTrue(audit.describe(row, 17, 2, server, "abc"))
        for bad in (dict(physical=2), dict(q=[2, 7000]), dict(reductions=127),
                    dict(env={"HCCL_DETERMINISTIC": "strict"}), dict(calls=row["calls"][::-1])):
            with self.assertRaises(RuntimeError):
                audit.describe(dict(row, **bad), 17, 2, server, "abc")


if __name__ == "__main__":
    unittest.main()
