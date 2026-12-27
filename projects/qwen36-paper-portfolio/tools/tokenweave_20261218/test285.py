import unittest
from pathlib import Path
import zipfile

import audit285 as a


class Audit(unittest.TestCase):
    def test_partial_draft_on_tail(self):
        # Ten active decodes, but only nine carry a second token.
        frames = [[0, 0, 1, 2], [1, 7168, 10, 19], [1, 1792, 10, 20]]
        short = dict(step=1, scheduled=7187, requests=11, spec=9)
        full = dict(step=2, scheduled=1812, requests=11, spec=10)
        self.assertEqual(a.align(frames, [short, full]), {2:short, 3:full})
        for wrong in (dict(short, spec=10), dict(short, scheduled=7188),
                      dict(short, requests=10), dict(short, step=2)):
            with self.assertRaises(ValueError):
                a.align(frames, [wrong, full])
        with self.assertRaises(ValueError):
            a.align(frames, [short])

    def test_no_hidden_write(self):
        rows = [dict(scheduled=148, readbacks=1, hits=[3]), dict(scheduled=3852, readbacks=1, hits=[])]
        self.assertEqual(a.counts(rows, {148})["outside_guard"], 1)
        with self.assertRaises(ValueError):
            a.counts(rows, {3852})

    def test_no_false_stability(self):
        def row(r, s):
            return {"rows":{"R":{"ids":r}, "S":{"ids":s}}}
        trials = [(row([j], [3, 5]), row([j+1], [3, 5 if j != 2 else 4])) for j in (1, 2, 3)]
        rec = a.stability(trials, ["R", "S"])
        self.assertEqual(rec["stable_misses"], [dict(key="S", round=2, first=2)])
        self.assertEqual(rec["outside_native"], 2)
        self.assertEqual(rec["minimum_fixed_misses"], 2)
        self.assertEqual(rec["native_pair_equal"], {"1-2":1, "1-3":1, "2-3":1})
        with self.assertRaises(ValueError):
            a.stability(trials, ["R", "R"])

    def test_wheel(self):
        wheel = Path(__file__).resolve().parents[2]/"plugin/q38_weave/wheels/q38_weave-0.2.1-py3-none-any.whl"
        with zipfile.ZipFile(wheel) as z:
            code = z.read("q38_weave/vtc22.py")
        valid = a.totals(code)
        self.assertTrue({146, 148, 916, 1810, 1812, 2708, 7188, 7314} <= valid)
        self.assertFalse({258, 4736, 3852} & valid)
        with self.assertRaises(ValueError):
            a.totals(code+b" ")


if __name__ == "__main__":
    unittest.main()
