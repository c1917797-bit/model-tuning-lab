"""CPU contract tests only. No kernel compilation, model execution or timing."""
import unittest
import torch

import xy_check30 as c


def mock_invoke(x, w, out, *, group, dest):
    out[dest.long()] = torch.nn.functional.linear(x, w)
    return out


class GuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        # Three virtual zones give the same projection contract at tiny scale.
        x = torch.arange(44).reshape(11, 4).bfloat16()
        self.w = torch.eye(4).bfloat16()
        self.idx = [0, 3, 6, 1, 4, 7, 2, 5, 8, 9, 10]
        self.xs = x[self.idx].split([3, 3, 5])
        self.ids = c.destinations(self.xs, self.idx)
        self.ref = x

    def go(self, fn):
        return c.preflight(fn, self.xs, self.w, self.ids, self.ref, 4)

    def test_scatter_order(self):
        for d in self.ids:
            self.assertTrue(d.is_contiguous() and not d.storage_offset())
            self.assertEqual(d.dtype, torch.int32)
        result = self.go(mock_invoke)
        self.assertTrue(result["exact"])
        self.assertEqual(result["compared"], 44)
        self.assertEqual([r["rows"] for r in result["pieces"]], [3, 3, 5])

    def test_first_difference_is_in_piece_order(self):
        def changed(x, w, out, **kw):
            mock_invoke(x, w, out, **kw)
            if len(x) == 5:
                out[5, 1] = -1
                out[9, 0] = -2
            return out
        result = self.go(changed)
        self.assertFalse(result["exact"])
        self.assertEqual(result["differing"], 2)
        self.assertEqual(result["pieces"][2]["first"],
                         dict(piece_row=1, packed_row=7, logical_row=5, column=1))

    def test_pending_write_rejected_even_if_repaired(self):
        def spill(x, w, out, **kw):
            mock_invoke(x, w, out, **kw)
            out[10, 0] = self.ref[10, 0]
            return out
        r = self.go(spill)
        self.assertEqual(r["differing"], 0)
        self.assertEqual(r["pieces"][0]["pending_writes"], 1)
        self.assertFalse(r["exact"])

    def test_prior_clobber_and_negative_zero(self):
        def spill(x, w, out, **kw):
            mock_invoke(x, w, out, **kw)
            if len(x) == 5:
                out[0, 0] = -0.0
            return out
        result = self.go(spill)
        self.assertEqual(result["pieces"][2]["prior_clobbers"], 1)
        self.assertEqual(result["differing"], 1)
        self.assertFalse(result["exact"])

    def test_boundary_write_stops_the_stage(self):
        def spill(x, w, out, **kw):
            mock_invoke(x, w, out, **kw)
            guard = out.as_strided((len(out) + 2, 4), (4, 1), storage_offset=0)
            guard[0, 1] = guard[-1, 1] = -1
            return out
        r = self.go(spill)
        self.assertTrue(r["boundary_damage"])
        self.assertEqual(len(r["pieces"]), 1)
        self.assertEqual(r["pieces"][0]["suffix_writes"], 1)
        self.assertEqual(r["pieces"][0]["prefix_writes"], 1)
        self.assertFalse(r["exact"])

    def test_skipped_and_private_output(self):
        r = self.go(lambda x, w, out, **kw: out)
        self.assertEqual(r["pieces"][0]["nonfinite"], 12)
        self.assertFalse(r["exact"])
        with self.assertRaisesRegex(RuntimeError, "return supplied"):
            self.go(lambda x, w, out, **kw: out.clone())

    def test_indices_groups_and_registry(self):
        for bad in [self.idx[:-1], self.idx[:-1] + [4], self.idx[:-1] + [-1],
                    self.idx[:-1] + [11]]:
            with self.assertRaisesRegex(RuntimeError, "permutation"):
                c.destinations(self.xs, bad)
        for groups in [[], [False], [True], [4, 4], [2]]:
            with self.assertRaisesRegex(RuntimeError, "group"):
                c.selected(groups)
        self.assertEqual(c.selected([1, 8]), (1, 8))
        for _, _, n in c.frame.FRAMES:
            k, idx, spans = c.frame._layout(n)
            self.assertEqual(len(spans), 36)
            self.assertEqual(sorted(idx), list(range(n)))
            self.assertGreater(n, k+k)

    def test_both_clocks_orders_floor_and_peak(self):
        def pairs():
            return [dict(order="AB" if i % 2 == 0 else "BA",
                         A=dict(wall_ms=1.5, device_ms=1.4, peak=100),
                         B=dict(wall_ms=1.2, device_ms=1.1, peak=80)) for i in range(12)]
        self.assertTrue(c.summarize(pairs(), 20)["eligible"])
        self.assertFalse(c.summarize(pairs(), 21)["eligible"])
        x = pairs()
        for row in x:
            row["B"]["device_ms"] = 1.14
        self.assertFalse(c.summarize(x, 20)["eligible"])
        x = pairs()
        for row in x[1:10:2]:
            row["B"]["device_ms"] = 1.5
        self.assertFalse(c.summarize(x, 20)["eligible"])
        x[0]["A"]["wall_ms"] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "timing"):
            c.summarize(x, 20)


if __name__ == "__main__":
    unittest.main()
