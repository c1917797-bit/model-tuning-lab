"""Queue and block-boundary counterexamples. No host files or model required."""
from pathlib import Path
import unittest

from frontier358 import BLOCK, LIMIT, barrier, classify, envelope, prefix_lengths, runtime, side


def chunk(n, start, available):
    end = min(start+available, n)
    if end < n:
        end = end//BLOCK*BLOCK
    if start < n//BLOCK*BLOCK < end:
        end = n//BLOCK*BLOCK
    return end-start


def frame(first, second, gap=0):
    return 17, "hash", [first, second], gap, []


class Frontier(unittest.TestCase):
    def test_untrusted_code_cannot_execute(self):
        path = Path(__file__)
        with self.assertRaises((KeyError, ValueError)):
            runtime(path, path, path)

    def test_tail_and_full_block_boundary(self):
        prior = set()
        x = [2]*BLOCK
        sizes, before, head, upper = prefix_lengths([x+[3], x+[4], x], prior)
        self.assertEqual(before, [0,0,0])
        self.assertEqual(head, [0,BLOCK,0])
        self.assertEqual(upper, head)
        self.assertEqual(prefix_lengths([x+[4], x+[5]], prior)[1], [BLOCK,BLOCK])
        self.assertEqual(envelope(sizes, head, chunk)[0], (1,BLOCK,0,0))
        self.assertEqual(envelope([1000,1000], [BLOCK,BLOCK], chunk)[0], (1,104,0,0))

    def test_capacity_exact_and_short(self):
        sizes = [97]+[260]*30+[262]
        plan = envelope(sizes, [0]*32, chunk)
        self.assertEqual(plan[1][-1], (31,LIMIT-2,1,2))
        sizes[-1] += 1
        plan = envelope(sizes, [0]*32, chunk)
        self.assertEqual(plan[1][-1], (30,7800,1,2))
        self.assertEqual(side(frame(plan[0], (29,7540,1,2)), plan), "short")
        self.assertEqual(side(frame(plan[0], (29,7541,1,2)), plan), "unknown")
        self.assertEqual(side(frame((2,357,0,0), plan[1][-1]), plan), "multi")

    def test_first_prompt_still_running(self):
        plan = envelope([1803,1000,500], [0,0,0], chunk)
        self.assertEqual(plan[0], (1,1792,0,0))
        self.assertEqual(plan[1], [(1,11,0,0),(2,907,0,0),(3,1407,0,0)])

    def test_same_step_guard_and_prior_hit(self):
        prefix = [5]*BLOCK
        prompts = [[3]*405, prefix+[1]*200, prefix+[2]*300, [4]*278]
        sizes, before, head, upper = prefix_lengths(prompts, set())
        self.assertEqual(barrier(prompts,sizes,head,upper,chunk), 2)
        actual = frame((1,405,0,0),(1,BLOCK,1,2),BLOCK)
        out = classify(prompts,set(),actual,actual,chunk)
        self.assertEqual(out["case"], "full/full")
        self.assertEqual(out["stop"], 2)
        sizes, _, head, upper = prefix_lengths(prompts, {tuple(prefix)})
        self.assertIsNone(barrier(prompts,sizes,head,upper,chunk))
        self.assertEqual(envelope(sizes,head,chunk)[1][-1], (3,778,1,2))

    def test_conflicting_prefix_gap_is_retained(self):
        x = [7]*BLOCK
        prompts = [[1]*300,x+[3]*222,x+[4]*222]
        actual = frame((1,300,0,0),(1,896,1,2),0)
        self.assertEqual(classify(prompts,set(),actual,actual,chunk)["case"],
                         "gap_unknown/gap_unknown")

    def test_later_gap_cannot_reach_the_second_step(self):
        x = [5]*BLOCK
        prompts = [[j]*800 for j in range(13)] + [x+[4], x+[6]]
        actual = frame((1,800,0,0),(10,8000,1,2))
        out = classify(prompts,set(),actual,actual,chunk)
        self.assertFalse(out["gap_ok"])
        self.assertEqual(out["case"], "full/full")


if __name__ == "__main__":
    unittest.main()
