import unittest

from first130 import budget


class Reach(unittest.TestCase):
    def setUp(self):
        self.steps = [(0, 0, 32, 64)]*329
        self.steps[258] = (0, 0, 32, 63)
        self.steps[299] = (0, 0, 15, 29)

    def test_inclusive(self):
        out = budget(self.steps, 1, (15, 29, 16), {"a": 370, "b": 371, "c": 452, "d": 453})
        self.assertEqual(out["first_possible"]["before_bound"], ["a"])
        self.assertEqual(out["first_receipt_shape"]["before_bound"], ["a", "b", "c"])
        self.assertEqual(out["first_receipt_shape"]["remaining_inclusive"], 30)

    def test_earliest_match_and_no_mixed(self):
        self.steps[180] = (1, 23, 15, 29)
        self.steps[285] = (0, 0, 15, 29)
        out = budget(self.steps, 1, (15, 29, 16), {})
        self.assertEqual(out["receipt_shape_occurrences"], 2)
        self.assertEqual(out["first_receipt_shape"]["first_step"], 286)
        self.assertEqual(out["first_possible"]["first_step"], 259)

    def test_require_complete_and_mtp1(self):
        for pairs, first in [(1, (15, 29, 15)), (2, (15, 29, 16)), (1, (13, 25, 16))]:
            with self.assertRaises(ValueError):
                budget(self.steps, pairs, first, {})


if __name__ == "__main__":
    unittest.main()
