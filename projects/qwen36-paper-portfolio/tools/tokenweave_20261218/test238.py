import unittest

from coverage238 import reconcile


class WorkerCoverage(unittest.TestCase):
    def setUp(self):
        self.frames = [(0, 1, 128, 0, 0), (1, 1, 128, 2, 4), (2, 0, 0, 2, 4)]
        self.rows = [[128, 0, 132, 4, 0] for _ in range(4)]

    def test_idle_omitted_from_engine_log(self):
        self.assertEqual(reconcile(self.frames, self.rows), dict(
            calls=5, steps=3, idle=[1, 4], mixed=1, prefill=1, decode=1))

    def test_missing_or_different_rank(self):
        with self.assertRaises(ValueError):
            reconcile(self.frames, self.rows[:3])
        self.rows[0].pop(1)
        with self.assertRaises(ValueError):
            reconcile(self.frames, self.rows)

    def test_observer_disagrees_or_log_skips(self):
        with self.assertRaises(ValueError):
            reconcile(self.frames, [[128, 128, 4]] * 4)
        with self.assertRaises(ValueError):
            reconcile(self.frames[1:], [[132, 4]] * 4)
