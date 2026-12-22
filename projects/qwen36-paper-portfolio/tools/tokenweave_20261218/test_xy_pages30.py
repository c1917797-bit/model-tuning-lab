"""Host-only checks of combined-page addressing, causality and frozen gates."""
import unittest

import torch

import xy_attn30 as a
import xy_pages30 as p


def simulate(x, caches, ids, plan, tile):
    """CPU64 checks page semantics. This is not a BF16 device emulator."""
    table = p.pages(ids, plan)
    result = torch.empty((len(x), 6, 256), dtype=torch.float64)
    hits = torch.zeros(len(x), dtype=torch.int32)
    for slot, start, n, past, off in plan.jobs().tolist():
        idx = torch.arange(off, min(off + 16, n))
        q = x[start + idx, :6].double().transpose(0, 1)
        acc = torch.zeros_like(q)
        mx = torch.full(q.shape[:2], -1e30, dtype=torch.float64)
        den = torch.zeros_like(mx)
        end = past + min(n, off + 16)
        for j in range(0, end, tile):
            position = j + torch.arange(tile)
            page = int(table[slot, j // 128])
            old = position < past
            fresh = (~old) & (position < end)
            pos = (position - past).clamp(0, end - past - 1)
            assert 0 <= int(pos.min()) <= int(pos.max()) < n
            blocks = []
            for h, cache in enumerate(caches):
                b = torch.zeros((tile, 256), dtype=a.BF)
                b[old] = cache[page, position[old] % 128]
                b[fresh] = x[start+pos[fresh], 6+h]
                blocks.append(b.double())
            causal = ((past+idx[:, None] >= position) & (position < end))
            s = (q @ blocks[0].T * 0.0625).masked_fill(~causal, -1e30)
            nxt = torch.maximum(mx, s.amax(dim=-1))
            alpha = (mx - nxt).exp()
            prob = (s - nxt[:, :, None]).exp().masked_fill(~causal, 0)
            den = den * alpha + prob.sum(dim=-1)
            acc = acc * alpha[:, :, None] + prob @ blocks[1]
            mx = nxt
        result[start+idx] = (acc / den[:, :, None]).transpose(0, 1)
        hits[start+idx] += 1
    assert (hits == 1).all()
    return result


class CombinedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_logical_table(self):
        _, _, ids, _ = a.fixture()
        self.assertEqual(p.pages(ids, a.PLAN).tolist(),
                         [[7, 2, 5], [1, 0, 0], [0, 0, 0], [6, 0, 0]])
        # A long suffix can require more pages than the original table.
        plan = a.HostPlan((263, 16), (127, 0))
        self.assertEqual(p.pages(torch.tensor([[3], [-1]]), plan).tolist(),
                         [[3, 0, 0, 0], [0, 0, 0, 0]])

    def test_page_crossing_and_empty_history(self):
        x, cache, ids, live = a.fixture()
        ref = a.reference64(a.dense_inputs(x, cache, ids, a.PLAN))
        poison = [c.masked_fill(~live[:, :, None], torch.nan) for c in cache]
        for tile in (128, 64):
            y = simulate(x, poison, ids, a.PLAN, tile)
            self.assertTrue(bool(torch.isfinite(y).all()))
            self.assertEqual(a.bitdiff(y.to(a.BF), ref.to(a.BF)), 0)
            self.assertEqual(a.bitdiff(y[20].to(a.BF), x[20, 7].expand(6, -1)), 0)

    def test_causal_suffix_no_other_slot_read(self):
        x, cache, ids, _ = a.fixture()
        changed = x.clone()
        changed[19, 6:] *= -1
        for tile in (128, 64):
            y = simulate(x, cache, ids, a.PLAN, tile)
            z = simulate(changed, cache, ids, a.PLAN, tile)
            self.assertTrue(torch.equal(y[:19], z[:19]))
            self.assertTrue(torch.equal(y[20:], z[20:]))
            self.assertFalse(torch.equal(y[19], z[19]))

    def test_screen_integrity(self):
        for tile in (128, 64):
            screen = p.build_screen(tile)
            self.assertIs(screen.__code__, a.screen.__code__)
            for key in ("native", "reference64", "fixture", "errors", "bitdiff"):
                self.assertIs(screen.__globals__[key], getattr(a, key))
            trial = screen.__globals__["trial"]
            self.assertIs(trial.__code__, a.trial.__code__)
            launch = trial.__globals__["launch"]
            self.assertIs(launch.func, p.launch)
            self.assertEqual(launch.keywords, {"kv_tile": tile})
            self.assertIs(a.trial.__globals__["launch"], a.launch)
            self.assertIs(a.screen.__globals__["trial"], a.trial)
        for tile in (16, 0, 256, 64.0):
            with self.assertRaisesRegex(ValueError, "invalid KV"):
                p.build_screen(tile)


if __name__ == "__main__":
    unittest.main()
