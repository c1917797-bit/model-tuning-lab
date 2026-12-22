"""CPU checks for S63 lifetimes, logical rows and source binding only."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import bridge63 as b
import held28
from test_weave import CPU, check_bits, inputs
import test_xy23 as fixture

HOLD = [(18, 7, 7696), (36, 6, 7712), (49, 23, 7212), (56, 18, 7218)]
GEOM = held28.SCREEN + HOLD


class Bridge(unittest.TestCase):
    setUpClass = classmethod(fixture.Selection.setUpClass.__func__)

    def layout(self, n):
        return held28.layout_for(GEOM)(self.flow, n)["A"]

    def setup_flow(self, n, arm, ba=True, fence=False, slow=False):
        cut = self.layout(n)
        flows, pins, route = b.programs(cut)
        flow, k = flows[arm], cut["k"]
        d = inputs(n)
        t = CPU(d)
        t.torch.bfloat16 = torch.bfloat16
        ref = t.compute()
        if ba:
            w = torch.arange(96).view(24, 4).bfloat16()
            d["wba"] = w
            ref["ba"] = torch.nn.functional.linear(ref["norm2"].float(), w.float()).bfloat16()
        t.calls.clear()
        t.main.clock = t.comm.clock = 0
        order = flow.indices(torch, "cpu", n, k)
        chunks = tuple(d["res"].index_select(0, rows) for rows in order[0].split(cut["pieces"]))
        state = dict(d, packed_in=True, packed_out=True,
                     res=flow.ResidualPieces(chunks, t.comm, order, k))
        # Exercise the accelerator allocator handoff without a device.
        class Lease:
            device = SimpleNamespace(type="npu")
            def __init__(self, tensor):
                self.tensor = tensor
            def record_stream(self, stream):
                selftest.assertIs(stream, t.main)
                selftest.assertIs(t.active, t.main)
                selftest.assertEqual(t.calls[-1][0], "wait")
                t.leases.append(self)
        selftest = self
        def cat(parts, dim=0):
            if len(parts) != 36:
                return torch.cat(parts, dim=dim)
            logical = torch.cat(parts, dim=dim)
            name = "norm_merge" if logical.shape[1] == 4 else "q_merge"
            t.op(name, logical, 1)
            if name == "norm_merge":
                check_bits(self, {"norm2":logical}, ref)
                if fence:
                    return Lease(logical)
            return logical
        def linear(x, w):
            if w is d.get("wba"):
                if isinstance(x, Lease):
                    x = x.tensor
                # Check the actual BA input, not just its inverse-restored output.
                check_bits(self, {"norm2":x}, ref)
                self.assertTrue(x.is_contiguous())
                t.op("wba", x, 30 if slow else 2)
                y = torch.nn.functional.linear(x.float(), w.float()).bfloat16()
                return Lease(y) if fence else y
            return t.linear(x, w)
        t.torch.cat = cat
        t.torch.nn.functional.linear = linear
        return flow, (t.torch, state, t.ar, t.norm, order, k, t.comm), t, ref

    def test_exact_inputs_outputs_and_clock_order(self):
        for step, layer, n in GEOM:
            ba = (layer + 1) % 4 != 3
            for arm in ("C", "Z"):
                with self.subTest(step=step, arm=arm):
                    flow, args, t, ref = self.setup_flow(n, arm, ba)
                    out = flow.compute(*args)
                    self.assertEqual(set(out), {"norm2","q","res2"} | ({"ba"} if ba else set()))
                    side = t.comm if arm == "Z" else t.main
                    events = [(op, stream) for op, stream, _ in t.calls
                              if op in ("norm_merge","q_merge","wq","wba")]
                    restored = [("norm_merge", side)]
                    proj = [("wq", t.main)]*3 + [("q_merge", t.main)]
                    gate = [("wba", side)] if ba else []
                    expected = (restored+gate+proj if arm=="Z"
                                else proj[:3]+restored+proj[3:]+gate)
                    self.assertEqual(events, expected)
                    self.assertEqual(len(t.main.waits), 7 if arm=="Z" else 6)
                    self.assertEqual(len(t.comm.waits), 7)
                    self.assertIs(t.active, t.main)
                    self.assertEqual([height for op,where,height in t.calls if op=="ar" and where is t.comm],
                                     self.layout(n)["pieces"]*2)
                    self.assertEqual([height for op,_,height in t.calls if op=="wba"], [n] if ba else [])
                    out["res2"] = flow.logical_residual(t.torch, out["res2"], t.comm, args[4], args[5])
                    check_bits(self, out, ref)

    def test_last_join_and_allocator_handoff(self):
        for has_ba in (False, True):
            flow, args, t, ref = self.setup_flow(7184, "Z", has_ba, fence=True, slow=True)
            out = flow.compute(*args)
            self.assertEqual(t.leases, [out[k] for k in (("norm2", "ba") if has_ba else ("norm2",))])
            self.assertEqual(t.calls[-2][:2], ("q_merge", t.main))
            self.assertEqual(t.calls[-1][:2], ("wait", t.main))
            self.assertTrue(all(x <= t.main.clock for x in t.main.waits))
            if has_ba:
                self.assertLess(t.comm.waits[-1], t.main.waits[-1])
                self.assertEqual(t.main.clock, t.main.waits[-1])
                check_bits(self, {"ba":out["ba"].tensor}, ref)

    def test_source_pins_and_bad_layout(self):
        cut = self.layout(7184)
        actual = b.sources(cut)
        flows, pins, _ = b.programs(cut)
        self.assertEqual(pins["C"], held28.VARIANTS["C"])
        self.assertEqual(pins["Z"], actual["Z"])
        self.assertNotEqual(pins["C"], actual["C"])
        self.assertEqual(actual, {k:v.source_sha256 for k,v in flows.items()})
        for altered in (dict(cut, pieces=[2304, 2305, 2575]), dict(cut, order_sha256="changed")):
            with self.assertRaises(RuntimeError):
                b.programs(altered)
        with self.assertRaises(RuntimeError):
            b.programs(cut, "packed")
        original = b.m.j.programs(cut)
        original[2]["logical"][0][1] += 1
        with patch.object(b.m.j, "programs", return_value=original):
            with self.assertRaisesRegex(RuntimeError, "BA input order"):
                b.programs(cut)

    def test_bad_arguments_rejected_before_first_collective(self):
        flow, args, t, _ = self.setup_flow(7184, "Z")
        for weight in (torch.zeros(23, 4).bfloat16(), torch.zeros(24, 4)):
            with self.assertRaisesRegex(ValueError, "BA weight"):
                flow.compute(args[0], dict(args[1], wba=weight), *args[2:])
        for stream in (t.main, None):
            with self.assertRaises(ValueError):
                flow.compute(*args[:-1], stream)
        self.assertEqual(t.calls, [])

    def test_error_fences_without_retry(self):
        for failure in ("wba", "wq"):
            flow, args, t, ref = self.setup_flow(7184, "Z")
            saved = t.torch.nn.functional.linear
            def fail(x, w):
                if w is args[1][failure]:
                    t.op("fail", x, 1)
                    raise RuntimeError("interrupted projection")
                return saved(x, w)
            t.torch.nn.functional.linear = fail
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                flow.compute(*args)
            self.assertIs(t.active, t.main)
            self.assertEqual(sum(name=="ar" for name,_,_ in t.calls), 6)
            self.assertEqual(sum(name=="fail" for name,_,_ in t.calls), 1)
            self.assertEqual([(k, q) for k,q,n in t.calls[-2:]], [("wait", t.main),("wait", t.comm)])

    def test_packed_rows_are_rejected_at_ba(self):
        flow, args, t, _ = self.setup_flow(7184, "Z")
        # A packed BA followed by an inverse could hide an input order error
        # in a CPU matrix multiply. Check before the projection itself.
        flow.scatter = lambda pt, parts, spans: torch.cat(parts, dim=0)
        with self.assertRaisesRegex(AssertionError, "norm2"):
            flow.compute(*args)
        self.assertFalse(any(name == "wba" for name, _, _ in t.calls))


if __name__ == "__main__":
    unittest.main()
