"""Host-only checks. No JIT dispatch, performance claim or numerical waiver."""
import unittest

import torch

import xy_attn30 as a


def simulate(qkv, stores, table, plan):
    """Simulate the device tiling using CPU64 for the two cube operations."""
    y = torch.full((len(qkv), 6, 256), torch.nan, dtype=torch.float64)
    hits = torch.zeros(len(qkv), dtype=torch.int32)
    for slot, base, n, past, off in plan.jobs().tolist():
        idx = torch.arange(off, min(off + a.TILE, n))
        q = qkv[base+idx, :6].double().transpose(0, 1)
        mx = torch.full(q.shape[:2], -1e30, dtype=torch.float64)
        acc = torch.zeros_like(q)
        den = torch.zeros_like(mx)
        blocks = []
        for j in range(0, (past + 127) // 128 * 128, a.TILE):
            p = int(table[slot, j // 128])
            sl = slice(j % 128, j % 128 + a.TILE)
            mask = (j + torch.arange(a.TILE) < past)[None, :]
            blocks.append((stores[0][p, sl], stores[1][p, sl], mask))
        for j in range(0, off + a.TILE, a.TILE):
            fresh = qkv[base+j:base+min(j+a.TILE, n)]
            mask = idx[:, None] >= j + torch.arange(len(fresh))
            blocks.append((fresh[:, 6], fresh[:, 7], mask))
        for k, v, visible in blocks:
            scores = ((q @ k.double().T) * 0.0625).masked_fill(~visible, -1e30)
            top = torch.maximum(mx, scores.amax(dim=-1))
            alpha = (mx - top).exp()
            p = (scores - top.unsqueeze(-1)).exp().masked_fill(~visible, 0)
            den = alpha * den + p.sum(dim=-1)
            acc = acc * alpha[:, :, None] + p @ v.double()
            mx = top
        y[base+idx] = (acc / den[:, :, None]).transpose(0, 1)
        hits[base+idx] += 1
    assert (hits == 1).all()
    return y


class LayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        original = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, original)
        torch.set_num_threads(1)

    def setUp(self):
        self.x, self.buf, self.ids, self.live = a.fixture()
        self.out = self.x[:, :6].contiguous()
        self.k, self.v = (x[:, :128] for x in self.buf)

    def test_tiled_order_matches_dense(self):
        ref = a.reference64(a.dense_inputs(self.x, self.buf, self.ids, a.PLAN))
        y = simulate(self.x, self.buf, self.ids, a.PLAN)
        # Exact agreement after BF16 conversion. CPU arithmetic is diagnostic.
        self.assertEqual(a.bitdiff(y.to(a.BF), ref.to(a.BF)), 0)
        self.assertEqual(a.bitdiff(y[20].to(a.BF),
                                   self.x[20, 7].expand(6, -1)), 0)

    def test_cross_page_and_poison(self):
        self.assertEqual(int(self.live.sum()), sum(a.PLAN.histories))
        y = simulate(self.x, self.buf, self.ids, a.PLAN)
        self.buf[1][~self.live] = -512.0
        self.buf[0][~self.live] = -256.0
        self.assertTrue(torch.equal(y, simulate(self.x, self.buf, self.ids, a.PLAN)))
        self.buf[1][7, 0] = 100.0
        changed = simulate(self.x, self.buf, self.ids, a.PLAN)
        self.assertFalse(torch.equal(y[:2], changed[:2]))
        self.assertTrue(torch.equal(y[2:], changed[2:]))

    def test_future_and_other_slots(self):
        y = simulate(self.x, self.buf, self.ids, a.PLAN)
        self.x[19, 6:] *= -1
        z = simulate(self.x, self.buf, self.ids, a.PLAN)
        self.assertTrue(torch.equal(y[:19], z[:19]))
        self.assertFalse(torch.equal(y[19], z[19]))
        self.assertTrue(torch.equal(y[20:], z[20:]))

    def test_invalid_page_and_table(self):
        a._validate(self.x, self.k, self.v, self.ids, a.PLAN, self.out)
        for page in (-1, 2, 8):
            bad = self.ids.clone()
            bad[0, 0] = page
            with self.assertRaisesRegex(ValueError, "page"):
                a._validate(self.x, self.k, self.v, bad, a.PLAN, self.out)
        with self.assertRaisesRegex(ValueError, "page"):
            a._validate(self.x, self.k, self.v, self.ids[:, :2], a.PLAN, self.out)

    def test_reject_alias_and_wrong_layout(self):
        y = self.x.flatten()[:self.out.numel()].reshape_as(self.out)
        with self.assertRaisesRegex(ValueError, "alias"):
            a._validate(self.x, self.k, self.v, self.ids, a.PLAN, y)
        with self.assertRaisesRegex(ValueError, "strides"):
            a._validate(self.x, self.k[:1].expand_as(self.k),
                        self.v, self.ids, a.PLAN, self.out)
        with self.assertRaisesRegex(ValueError, "layout"):
            a._validate(self.x, self.k, self.v, self.ids, a.PLAN, self.x[:, :6])

    def test_lengths_and_grid(self):
        for args in [((0,), (0,)), ((1,), (-1,)), ((3,), (66046,)), ((1,), (0, 0)),
                     ((66048,)*3, (0,)*3), ((1.0,), (0,))]:
            with self.assertRaises(ValueError):
                a.HostPlan(*args)
        self.assertEqual(a.PLAN.jobs().tolist()[-1], [3, 37, 1, 256, 0])
        self.assertEqual(a.HostPlan((2,), (65536,)).jobs().tolist(), [[0, 0, 2, 65536, 0]])

    def test_bitdiff_signed_zero(self):
        self.assertEqual(a.bitdiff(torch.tensor([0.0], dtype=a.BF),
                                   torch.tensor([-0.0], dtype=a.BF)), 1)


if __name__ == "__main__":
    unittest.main()
