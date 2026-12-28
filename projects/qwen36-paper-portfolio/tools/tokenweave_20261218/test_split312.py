import itertools
import unittest

import split312 as s


def oracle(chunks, classes):
    """Direct K64 stripe lookup at every 64-element boundary, not a row-start sample."""
    rows = []
    for prefill, decode in chunks:
        n = prefill+decode
        quarter = n*20
        zone = (quarter+2)//3
        for row in range(decode, n):
            rows.append(tuple(classes[(j//quarter)*3+(j%quarter)//zone]
                              for j in range(80*row, 80*(row+1))))
    return rows


class TestSplit(unittest.TestCase):
    sizes = [10, 14, 4, 8, 7, 5, 10, 12, 19]
    classes = list(range(12))
    budget = 60

    def test_intervals_match_stripe_oracle(self):
        examples = [((79, 2),), ((12, 2), (67, 9)), ((1, 0), (77, 11), (1, 0)),
                    ((44, 1), (35, 18)), ((45, 2), (34, 3))]
        for classes in (self.classes, [3, 3, 1, 2, 1, 0, 0, 2, 2, 2, 1, 3], [0]*12):
            for a, b in itertools.product(examples, repeat=2):
                aa, bb = oracle(a, classes), oracle(b, classes)
                expected = [i for i in range(len(aa)) if aa[i] != bb[i]]
                ranges = s.different(s.profile(a, classes), s.profile(b, classes))
                self.assertEqual([i for lo, hi in ranges for i in range(lo, hi)], expected)

    def test_cut_enumeration(self):
        plan = s.choose(self.sizes, self.classes, self.budget)
        # Bound includes the original request in the third-step MTP1 reserve.
        self.assertEqual(sorted(plan["scores"]), [4, 5, 6])
        self.assertEqual((plan["selected"], plan["greedy"]), (4, 6))
        variants = {}
        for c in (4, 5, 6):
            left = sum(self.sizes[1:c+1])
            right = sum(self.sizes[c+1:])
            variants[c] = [oracle(((left, d), (right, g)), self.classes)
                           for d in (1, 2) for g in (0, c+1, 2*c+2)]
        for c, score in plan["scores"].items():
            self.assertEqual(score, max(sum(x != y for x, y in zip(a, b, strict=True))
                                        for k in variants if abs(c-k) <= 1
                                        for a in variants[c] for b in variants[k]))

    def test_no_forced_choice(self):
        plan = s.choose(self.sizes, [4]*12, self.budget)
        self.assertEqual(plan["reason"], "ambiguous")
        self.assertEqual(plan["selected"], plan["greedy"])
        self.assertFalse(plan["action"])
        self.assertEqual(s.choose([10, 896], self.classes)["reason"], "possible_apc")
        self.assertEqual(s.choose([10]+[800]*31, self.classes)["reason"], "no_two_step_split")
        self.assertEqual(s.choose([10, 20, 38], self.classes, 60)["reason"], "single_tail_step")
        self.assertEqual(s.choose([10, 58, 56], self.classes, 60)["reason"], "keep_greedy")
        self.assertEqual(s.choose([10, 58, 57], self.classes, 60)["reason"], "no_two_step_split")
        self.assertEqual(s.choose([10, 58, 1], self.classes, 60)["selected"], 1)

    def test_arm_counterexample(self):
        plan = s.choose(self.sizes, self.classes, self.budget)
        def result(cut):
            steps = [(1, 10, 0, 0), (cut, sum(self.sizes[1:cut+1]), 1, 2),
                     (8-cut, sum(self.sizes[cut+1:]), 0, 0), (0, 0, 1, 2)]
            return s.evaluate(self.sizes, self.classes, plan, steps, 0, self.budget, slots=(0, 1))
        a, b = result(4), result(6)
        self.assertEqual((a["outcome"], b["outcome"]), ("better", "worse"))
        self.assertEqual(a["selected"]["min_rows"], 0)
        self.assertEqual(b["greedy"]["min_rows"], 0)
        self.assertEqual(b["selected"]["slots"][0], [0, 0])
        self.assertEqual(b["selected"]["slots"][1], [14, 14])
        self.assertEqual(s.choose(self.sizes, self.classes, self.budget), plan)

    def test_fail_closed(self):
        for lengths in ([], [0], [3, -1], [True], [8]*33):
            with self.assertRaises(ValueError):
                s.choose(lengths, self.classes)
        with self.assertRaises(ValueError):
            s.choose([5, 6, 12], self.classes[:-1])
        with self.assertRaises(ValueError):
            s.different(((25, 0),), ((42, 0),))
        base = [(1, 10, 0, 0), (4, 33, 1, 2), (4, 46, 1, 2)]
        self.assertIsNone(s.observed(self.sizes, base, 1, self.budget))
        for steps in (base[:-1], base+[base[1]], base[:1]+[(4, 34, 1, 2), base[2]],
                      base[:1]+[(4, 33, 1, 1), base[2]], base[:2]+[(4, 46, 3, 7)]):
            self.assertIsNone(s.observed(self.sizes, steps, 0, self.budget))


if __name__ == "__main__":
    unittest.main()
