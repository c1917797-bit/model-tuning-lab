"""CPU-only tests for grouping, page bounds and exact per-request attribution."""
import unittest
from unittest.mock import patch

import torch

import xy_attn30 as a
import xy_pairpages30 as p


def simulate(x, caches, ids, plan, tile):
    """Test the grouped reduction in FP64, no device rounding claims."""
    table = p.group_table(ids, plan, tile)
    result = torch.full((len(x), 6, 256), torch.nan, dtype=torch.float64)
    for slot, start, n, past, off in plan.jobs().tolist():
        idx = torch.arange(off, min(off+16, n))
        q = x[start+idx, :6].double().transpose(0, 1)
        acc = torch.zeros_like(q)
        mx = torch.full(q.shape[:2], -1e30, dtype=torch.float64)
        den = torch.zeros_like(mx)
        end = past + min(n, off+16)
        for group in range(0, end, tile):
            chunks = []
            top = mx
            for j in range(group, group+tile, 128):
                pos = j + torch.arange(128)
                old = pos < past
                current = (~old) & (pos < end)
                page = int(table[slot, j // 128])
                src = (pos-past).clamp(0, end-past-1)
                blocks = []
                for h, cache in enumerate(caches):
                    b = torch.zeros((128, 256), dtype=torch.float64)
                    b[old] = cache[page, pos[old] % 128].double()
                    b[current] = x[start+src[current], 6+h].double()
                    blocks.append(b)
                visible = (pos[None, :] <= past + idx[:, None]) & (pos[None, :] < end)
                scores = (q @ blocks[0].T * 0.0625).masked_fill(~visible, -1e30)
                top = torch.maximum(top, scores.amax(dim=-1))
                chunks.append((scores, visible, blocks[1]))
            alpha = (mx - top).exp()
            den = den * alpha
            acc = acc * alpha[:, :, None]
            for scores, visible, v in chunks:
                prob = (scores - top[:, :, None]).exp().masked_fill(~visible, 0)
                den += prob.sum(dim=-1)
                acc += prob @ v
            mx = top
        result[start+idx] = (acc / den[:, :, None]).transpose(0, 1)
    return result


class PairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_partial_group(self):
        _, _, table, _ = a.fixture()
        for tile, width in ((128, 3), (256, 4), (512, 4)):
            ids = p.group_table(table, a.PLAN, tile)
            self.assertEqual(ids.shape, (4, width))
            self.assertEqual(ids[0, :3].tolist(), [7, 2, 5])
            self.assertFalse(bool(ids[:, 3:].any()))
        plan = a.HostPlan((513,), (1,))
        ids = p.group_table(torch.tensor([[3]], dtype=torch.int32), plan, 512)
        self.assertEqual(ids.tolist(), [[3, 0, 0, 0, 0, 0, 0, 0]])

    def test_grouped_real_positions(self):
        x, cache, ids, live = a.fixture()
        oracle = a.reference64(a.dense_inputs(x, cache, ids, a.PLAN))
        poison = [c.masked_fill(~live[:, :, None], torch.nan) for c in cache]
        for tile in p.TILES:
            v = simulate(x, poison, ids, a.PLAN, tile)
            self.assertTrue(bool(torch.isfinite(v).all()))
            self.assertEqual(a.bitdiff(v.to(a.BF), oracle.to(a.BF)), 0)
            changed = x.clone()
            changed[19, 6:] *= -1
            r = simulate(changed, poison, ids, a.PLAN, tile)
            self.assertTrue(torch.equal(v[:19], r[:19]))
            self.assertTrue(torch.equal(v[20:], r[20:]))
            self.assertFalse(torch.equal(v[19], r[19]))

    def test_slot_row_and_head(self):
        x = torch.zeros((38, 6, 256), dtype=a.BF)
        y = x.clone()
        y[1, 0, 3] = -0.0
        y[18, 5, 253:255] = -2
        y[18, 2, 198] = 4
        y[37, 5, 255] = -1
        rows = p.describe(x, y, a.PLAN, 5)
        self.assertEqual([r["differing"] for r in rows], [1, 3, 0, 1])
        self.assertEqual(rows[1]["first"], dict(row=16, tnd_row=18, head=2, channel=198))
        self.assertEqual(rows[1]["by_row_head"][16], [0, 0, 1, 0, 0, 2])
        self.assertEqual(rows[1]["by_head"], [0, 0, 1, 0, 0, 2])
        self.assertIsNone(rows[2]["first"])
        with self.assertRaisesRegex(ValueError, "mismatch count"):
            p.describe(x, y, a.PLAN, 4)

    def test_pinned_trial_and_reuse(self):
        for tile in p.TILES:
            observed = {}
            bound = p.build_screen(tile, observed)
            self.assertIs(bound.__code__, a.screen.__code__)
            for name in ("fixture", "reference64", "bitdiff", "errors"):
                self.assertIs(bound.__globals__[name], getattr(a, name))
            out = torch.tensor([1], dtype=a.BF)
            with patch.object(a, "native", return_value=out) as fia:
                self.assertIs(bound.__globals__["native"](1, 2), out)
                self.assertIs(observed["native"], out)
                fia.assert_called_once_with(1, 2)
        with patch.object(p.single, "launch", return_value=11) as original:
            self.assertEqual(p.launch(1, 2, 3, 4, 5, 6, kv_tile=128), 11)
            original.assert_called_once_with(1, 2, 3, 4, 5, 6)
        for bad in (64, 384, 512.0):
            with self.assertRaisesRegex(ValueError, "invalid"):
                p.build_screen(bad, {})


if __name__ == "__main__":
    unittest.main()
