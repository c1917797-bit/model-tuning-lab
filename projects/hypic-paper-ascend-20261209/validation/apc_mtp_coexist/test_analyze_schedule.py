"""CPU-only synthetic tests for the inference checks."""
import unittest
from unittest.mock import patch

import analyze_schedule as diag


class TestSchedule(unittest.TestCase):
    def setUp(self):
        env = patch.multiple(diag, APC=4, ALIGN=4, OUTPUT=4, PROMPT=10)
        env.start()
        self.addCleanup(env.stop)
        self.frames = [(1, 4, 0, 0), (2, 6, 0, 0), (1, 2, 1, 2),
                       (0, 0, 2, 3), (0, 0, 1, 1)]
        self.widths = [[1, 2, 1], [1, 2, 1]]

    def test_mixed_and_tail(self):
        ends, cuts, layout = diag.reconstruct(self.frames, self.widths)
        self.assertEqual(ends, [1, 2])
        self.assertEqual(cuts, [[4, 2], [4, 2]])
        self.assertEqual(layout[1], ([(8, 2), (4, 4)], []))
        self.assertEqual(layout[2], ([(8, 2)], [(10, 2)]))
        self.assertEqual(layout[3], ([], [(12, 1), (10, 2)]))

    def test_lost_last_step(self):
        with self.assertRaises(ValueError):
            diag.reconstruct(self.frames[:-1], self.widths)

    def test_changed_mtp_acceptance(self):
        with self.assertRaises(ValueError):
            diag.reconstruct(self.frames, [[1, 1, 2], [1, 2, 1]])

    def test_token_count_only_not_enough(self):
        self.frames[1] = (1, 6, 0, 0)
        with self.assertRaises(ValueError):
            diag.reconstruct(self.frames, self.widths)

    def test_tied_arrivals_rejected(self):
        with self.assertRaises(ValueError):
            diag.ranks([dict(first=1), dict(first=1)], "first")

    def test_inversions(self):
        self.assertEqual(diag.displacement([2, 1, 0], [0, 1, 2]),
                         dict(same_position=1, pair_inversions=3))


if __name__ == "__main__":
    unittest.main()
