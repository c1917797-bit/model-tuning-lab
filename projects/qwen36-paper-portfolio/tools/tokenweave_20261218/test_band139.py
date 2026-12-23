"""Offline S139 layout inverses, missing ranks, drift and negative controls."""
import unittest
import torch
import band139 as b


class PairTests(unittest.TestCase):
    def test_inverse(self):
        w = torch.arange(24, dtype=torch.float32).reshape(8, 3)
        x = torch.arange(15, dtype=torch.float32).reshape(5, 3)
        a, c = b.paired(torch, w)
        self.assertTrue(torch.equal(w, b.restore(torch, a, c, 0)))
        self.assertTrue(torch.equal(x @ w.T, b.restore(torch, x @ a.T, x @ c.T, 1)))
        self.assertEqual([h for h in b.HEIGHTS if b.guarded(h)], list(range(33, 49)))

    def test_reject_incomplete_and_hidden_drift(self):
        frames = [dict(step=i, layer=i+1, rows=7200+i*2) for i in range(4)]
        cfg = dict(inputs=dict(frames=frames), pin="test")
        docs = []
        for rank in range(4):
            items = []
            for f in frames:
                rows = [[h] + [[0, -1]]*4 + [[1, 0] if b.guarded(h) else [0, -1]]
                        for h in b.HEIGHTS+(f["rows"],)]
                items.append(dict(f, rows=rows))
            docs.append(dict(rank=rank, physical=rank+2, config=cfg, versions=["test"], frames=items))
        self.assertTrue(b.inspect(cfg, docs)["guarded_exact"])
        self.assertTrue(b.inspect(cfg, docs)["negative_reproduced"])
        docs[0]["frames"][0]["rows"][32][-1] = [0, -1]
        self.assertFalse(b.inspect(cfg, docs)["negative_reproduced"])
        docs[0]["frames"][0]["rows"][0][1] = [1, 0]
        self.assertFalse(b.inspect(cfg, docs)["guarded_exact"])
        with self.assertRaises(RuntimeError):
            b.inspect(cfg, docs[:-1])
        docs[2]["frames"][0]["rows"].pop()
        with self.assertRaises(RuntimeError):
            b.inspect(cfg, docs)
