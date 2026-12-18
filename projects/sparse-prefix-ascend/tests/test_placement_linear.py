"""Cross-check integer hull placement against independent search and legacy DP."""

import itertools
import random
import unittest

from sparse_prefix_ascend.placement_linear import solve
from sparse_prefix_ascend.planner import overlap_histogram, solve_distribution_aware


def recovered(depths, checkpoints):
    return sum(max((p for p in checkpoints if p <= d), default=0) for d in depths)


def exhaustive(depths, cap, step, slots, minimum):
    allowed = [p for p in range(step, cap + 1, step) if p >= minimum]
    return max(
        recovered(depths, plan)
        for size in range(min(slots, len(allowed)) + 1)
        for plan in itertools.combinations(allowed, size)
    )


class PlacementLinearTests(unittest.TestCase):
    def assert_valid(self, plan, cap, step, slots, minimum):
        self.assertEqual(plan, tuple(sorted(set(plan))))
        self.assertLessEqual(len(plan), slots)
        self.assertTrue(all(0 < p <= cap and p >= minimum and p % step == 0 for p in plan))

    def test_published_workload_and_block_alignment(self):
        observations = [2048] * 2 + [4096] * 6 + [8192] * 18
        self.assertEqual(solve(observations, 9216, 1536), (3072, 7680))
        self.assertEqual(solve(observations), (4096, 8192))
        self.assertEqual(solve([1023, 1024, 1025, 32768]), (1024, 16384))
        self.assertEqual(solve([29, 30, 39, 44, 99], 43, 10, 10, 21), (30, 40))
        self.assertEqual(solve([0, -2, 11, 999], 33, 10, 2, 0), (10, 30))

    def test_no_useful_checkpoint(self):
        self.assertEqual(solve([]), ())
        self.assertEqual(solve([0, 0, -1, 23]), ())
        self.assertEqual(solve([4096], slots=0), ())
        self.assertEqual(solve([4096], max_depth=1023), ())
        self.assertEqual(solve([4096], step=4097), ())
        self.assertEqual(solve([8192] * 50, slots=100000), (8192,))

    def test_all_small_histograms_with_ties(self):
        for weights in itertools.product(range(3), repeat=5):
            depths = [d for d, w in enumerate(weights, 1) for _ in range(w)]
            for minimum in (1, 3):
                for slots in (0, 1, 2, 3, 5):
                    plan = solve(depths, 5, 1, slots, minimum)
                    self.assert_valid(plan, 5, 1, slots, minimum)
                    self.assertEqual(recovered(depths, plan),
                                     exhaustive(depths, 5, 1, slots, minimum),
                                     (weights, minimum, slots, plan))

    def test_legacy_and_brute_force_with_partial_blocks(self):
        rng = random.Random(260505219)
        for _ in range(300):
            step = rng.randint(1, 23)
            cap = step * rng.randint(1, 8) + rng.randrange(step)
            depths = [rng.randint(-step, cap * 2) for _ in range(rng.randint(0, 22))]
            slots = rng.randrange(6)
            hist = overlap_histogram(depths, max_length=cap, block_size=step)
            old = solve_distribution_aware(hist, checkpoint_budget=slots, block_size=step)
            new = solve(depths, cap, step, slots, 1)
            self.assert_valid(new, cap, step, slots, 1)
            optimum = exhaustive(depths, cap, step, slots, 1)
            # The floating-point legacy solver may select a different tie.
            self.assertEqual(recovered(depths, old.positions), optimum)
            self.assertEqual(recovered(depths, new), optimum)
            minimum = rng.randint(0, cap + step)
            restricted = solve(depths, cap, step, slots, minimum)
            self.assert_valid(restricted, cap, step, slots, minimum)
            self.assertEqual(recovered(depths, restricted),
                             exhaustive(depths, cap, step, slots, minimum))

    def test_integer_scaling_and_order(self):
        step = 2**64 + 13
        depths = [i * step for i in [3, 11, 6, 9, 3, 2, 11, 3, 5, 9, 4]]
        cap = step * 11
        plan = solve(depths, cap, step, 3, step)
        self.assertEqual(plan, solve(depths[::-1], cap, step, 3, step))
        self.assertEqual(recovered(depths, plan), exhaustive(depths, cap, step, 3, step))

    def test_invalid_args(self):
        for kwargs in (dict(step=0), dict(step=-5), dict(minimum=-1),
                       dict(max_depth=-1), dict(slots=-1)):
            with self.assertRaises(ValueError):
                solve([], **kwargs)
        for kwargs in (dict(slots=1.5), dict(step=True), dict(max_depth=1.0)):
            with self.assertRaises(TypeError):
                solve([], **kwargs)
        with self.assertRaises(TypeError):
            solve([0, 1024.5])


if __name__ == "__main__":
    unittest.main()
