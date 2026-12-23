"""CPU fixtures for the S140 gate and audit only."""
import unittest
import torch
import band140 as s


class Gate(unittest.TestCase):
    def test_view_and_inverse(self):
        for h in (1, 16, 33, 48, 512, 1151, 1152, 3072):
            x = torch.arange(h*2, dtype=torch.float32).reshape(h, 2) % 4
            w = torch.arange(16, dtype=x.dtype).reshape(8, 2)
            weight = torch.cat(s.paired(torch, w), 0)
            def marker(a):
                g, u = a.chunk(2, 1)
                return 3*g + u
            full, act, view = s.project(torch, x, weight, marker)
            self.assertTrue(torch.equal(full, x @ w.T))
            self.assertTrue(torch.equal(act, marker(x @ w.T)))
            if h < 1152:
                self.assertTrue(torch.equal(view, act))
            else:
                self.assertIsNone(view)

    def test_independent_view(self):
        frames = [dict(step=i, layer=i+1, rows=7200+i*2) for i in range(4)]
        cfg = dict(inputs=dict(frames=frames), pin="test")
        docs = []
        for rank in range(4):
            items = []
            for f in frames:
                rows = [[h] + [[0, -1]]*4 + [[1, 0] if s.guarded(h) else [0, -1]] +
                        ([[0, -1], [0, -1], [1, 0]] if h < 1152 else [])
                        for h in s.HEIGHTS+(f["rows"],)]
                items.append(dict(f, rows=rows))
            docs.append(dict(rank=rank, physical=rank+2, config=cfg, versions=["test"], frames=items))
        v = s.inspect(cfg, docs)
        self.assertTrue(v["view_exact"] and v["guarded_exact"] and v["split_negative"])
        row = docs[1]["frames"][2]["rows"][0]
        row[6] = [1, 0]
        self.assertFalse(s.inspect(cfg, docs)["view_exact"])
        self.assertTrue(s.inspect(cfg, docs)["guarded_exact"])
        row.pop()
        with self.assertRaises(RuntimeError):
            s.inspect(cfg, docs)
