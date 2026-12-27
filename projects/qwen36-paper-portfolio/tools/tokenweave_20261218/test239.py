import unittest
from phase239 import summarize


class PhaseChecks(unittest.TestCase):
    def setUp(self):
        self.frames = [(0, 1, 8, 0, 0), (1, 1, 6, 1, 2), (2, 0, 0, 1, 2)]
        self.rows = []
        for i, size in enumerate([8, 8, 0, 2]):
            a = dict(alloc=12, peak=12, free=48, reserved=40)
            b = dict(peak=23-i, free=36, reserved_peak=52)
            cut = dict(free=35, reserved=53) if i == 1 else None
            self.rows.append(dict(index=i,n=size,before=a,after=b,trim=cut,replays=int(i==3)))

    def test_idle_is_not_decode(self):
        s = summarize(self.frames, self.rows)
        self.assertEqual(s["trim"]["reserved_drop"], 13)
        self.assertEqual(s["decode"]["replay_steps"], 1)
        self.assertEqual(s["mixed"]["max_delta"]["delta"], 10)
        self.assertEqual(s["prefill"]["highest"]["step"], 0)

    def test_cumulative_or_misaligned(self):
        self.rows[0]["before"]["peak"] += 1
        with self.assertRaises(ValueError):
            summarize(self.frames, self.rows)
        self.rows[0]["before"]["peak"] -= 1
        self.rows[1]["n"] -= 2
        with self.assertRaises(ValueError):
            summarize(self.frames, self.rows)

    def test_missing_or_repeated_cut(self):
        self.rows[0]["trim"] = self.rows[1]["trim"]
        with self.assertRaises(ValueError):
            summarize(self.frames, self.rows)
        self.rows[0]["trim"] = self.rows[1]["trim"] = None
        with self.assertRaises(ValueError):
            summarize(self.frames, self.rows)
