import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import rows85 as r


class Rows(unittest.TestCase):
    def test_exact(self):
        # Preserve -0 and distinguish two NaN payloads, even in the last byte.
        a, b = bytes.fromhex("0000"), bytes.fromhex("0080")
        x, y = bytes.fromhex("c17f"), bytes.fromhex("c27f")
        data = a+a+b+a+b+x+y
        out = r.classify([data]*4, [3, 2, 2], [0, 1], 2)
        self.assertEqual(out["common"], dict(rows=7, unique=4, redundant=3,
                         equal_pairs=4, within_slot_redundant=1, additional_across_slots=2))
        self.assertEqual(out["prefill_only"]["unique"], 2)
        self.assertEqual([v["redundant"] for v in out["per_rank"]], [3]*4)
        self.assertNotIn("c17f", json.dumps(out))

    def test_missing_or_unshared(self):
        for data in ([b"ab"]*3, [b"ab"]*5, [b"ab"]*3+[b"ba"], [b"a"]*4):
            with self.assertRaises(ValueError):
                r.classify(data, [1, 1], [1], 1)

    def test_mixed_only(self):
        for pre in ([], [0, 1], [1, 1], [2], [True]):
            with self.assertRaises(ValueError):
                r.classify([b"ab"]*4, [1, 1], pre, 1)

    def test_duplicate_slots_separate(self):
        data = [b"aabcab"]*4
        out = r.classify(data, [2, 2, 2], [1], 1)
        self.assertEqual(out["prefill_only"]["redundant"], 0)
        self.assertEqual(out["common"]["redundant"], 3)
        self.assertEqual(out["common"]["additional_across_slots"], 2)

    def test_piece_budget(self):
        nodes = {(op, i): (1., 1.+i+1, []) for i in range(3)
                 for op in ("gate", "act", "down")}
        # Three rows at 2 ms each, one at 1.5 ms. No credit for SUM.
        nodes["ar", 0] = (1, 100, [])
        self.assertEqual(r.envelope(nodes, [2, 3, 9], 4), 7.5)
        self.assertEqual(r.envelope(nodes, [2, 3, 9], 0), 0.)
        with self.assertRaises(ValueError):
            r.envelope(nodes, [2, 3, 9], 14)

    def test_project_rank_switch(self):
        c = r.load(Path(__file__).parent, "comm67", r.READER)
        lib = SimpleNamespace(ORDERS=("CDFE", "DECF", "EFDC", "FCED"), nodes=lambda e:e)
        rec = []
        for rank in range(4):
            # Slowest rank changes from 0 to 1 after the hypothetical saving.
            dur = 4 if rank == 0 else 1
            nodes = {(op, i): (0, dur, []) for i in range(3)
                     for op in ("gate", "act", "down")}
            arm = dict(timeline=[nodes]*6, burst_ms=600-6*rank, wall_ms=700-6*rank)
            samples = [dict(order=o, values={"E": arm}) for o in lib.ORDERS]*3
            rec.append(dict(layout={"pieces":[3]*3}, samples=[None]*2+samples))
        self.assertFalse(r.project(c, lib, rec, [3]*3, 0)["reaches_proxy"])
        out = r.project(c, lib, rec, [3]*3, 1)
        self.assertTrue(out["reaches_proxy"])
        for clock in out["ms_per_chain"].values():
            self.assertEqual(clock["median_ms"], 2.)
        rec[2]["samples"][2]["values"]["E"]["timeline"].pop()
        with self.assertRaises(ValueError):
            r.project(c, lib, rec, [3]*3, 1)


if __name__ == "__main__":
    unittest.main()
