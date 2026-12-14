"""Run with python3 -B path/to/test_throughput_budget.py. No device or model."""

import unittest

from throughput_budget import budget


class BudgetTest(unittest.TestCase):
    def test_native_mtp1_two_independent_snapshots(self):
        for wall, full_batch, ceiling in [
            (16384 / 126.9936409558917, 10.61508, 8.96549568),
            (128.26807533, 10.42685, 8.84821926),
        ]:
            result = budget(wall, 15, full_batch)
            self.assertAlmostEqual(result["upper_gain_pct"], ceiling)
            self.assertEqual(result["action"], "redirect_standalone")

    def test_including_tail_is_only_a_hypothesis(self):
        result = budget(128.26807533, 15, 10.42685 + 15.88349)
        self.assertAlmostEqual(result["required_net_saving_s"], 16.73061852)
        self.assertEqual(result["action"], "test_hypothesis")

    def test_overhead_at_threshold(self):
        self.assertEqual(budget(115, 15, 16, 1)["action"], "test_hypothesis")
        self.assertEqual(budget(115, 15, 16, 1.01)["action"], "redirect_standalone")
        self.assertLess(budget(10, 5, 1, 2)["upper_gain_pct"], 0)

    def test_missing_is_different_from_zero_or_unbounded(self):
        self.assertEqual(budget(10, 15)["action"], "measure_coverage")
        self.assertEqual(budget(10, 15, 0)["action"], "redirect_standalone")
        self.assertTrue(budget(10, 15, 10)["unbounded"])
        self.assertIsNone(budget(10, 15, 10)["upper_gain_pct"])

    def test_invalid_times_and_target(self):
        for args in [(0, 15), (10, 0), (10, 15, -1), (10, 15, 11),
                     (10, 15, 3, -1), (10, float("inf")), (10, 15, float("nan"))]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                budget(*args)


if __name__ == "__main__":
    unittest.main()
