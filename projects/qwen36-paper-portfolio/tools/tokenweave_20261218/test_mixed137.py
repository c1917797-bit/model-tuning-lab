"""Offline bounds for verified waves. No device or generated programs."""
import unittest
from mixed137 import early
from risk138 import count
from split137 import first


class Bound(unittest.TestCase):
    def test_positions(self):
        self.assertIsNone(first([1, 2], [1, 2]))
        self.assertEqual(first([3], [4]), 1)
        self.assertEqual(first([3], [3, 5]), 2)
        self.assertEqual(first([3, 2, 1], [3, 4, 1]), 2)
    def test_limit_applies_before_step(self):
        rows = [(0, 6, 90, 0, 0), (1, 1, 50, 6, 12), (2, 1, 70, 6, 12)]
        events = [dict(requests=7, scheduled=x, spec=6, hits=list(range(48))) for x in (62, 82)]
        r = early(rows, [1, 2], events, background=140)
        self.assertEqual(r["all_48_layer_steps"], [1])
        self.assertFalse(r["individual_slots_observed"] or r["numerical_credit"])
        events[0]["hits"].pop()
        self.assertEqual(early(rows, [1, 2], events)["all_48_layer_steps"], [2])

    def test_deny_unbound(self):
        rows = [(0, 6, 80, 0, 0), (1, 1, 32, 6, 12)]
        with self.assertRaises(ValueError):
            early(rows, [], [])
        with self.assertRaises(ValueError):
            early(rows, [1], [dict(requests=7, scheduled=43, spec=6)])
        with self.assertRaises(ValueError):
            early(rows[:1]+[(1, 1, 32, 7, 14)], [], [])
        with self.assertRaises(ValueError):
            early(rows[1:], [], [])

    def test_height_bounds(self):
        rows = [(0, 0, 0, 1, 2), (1, 2, 42, 0, 0), (2, 0, 0, 13, 25),
                (3, 0, 0, 16, 32), (4, 0, 0, 24, 48), (5, 0, 0, 25, 50)]
        out = count(rows, 1, len(rows), 42)
        self.assertEqual(out["down_risk"], [1, 4])
        self.assertEqual(out["qkv_risk"], [3])
        self.assertEqual(out["qkv_with_possible_padding"], [2, 3])
        self.assertFalse(out["device_path_proven"])
        for begin, total, context in [(2, 6, 42), (1, 5, 42), (1, 6, 40)]:
            with self.assertRaises(ValueError):
                count(rows, begin, total, context)
