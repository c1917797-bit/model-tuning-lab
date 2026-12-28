from itertools import product
import unittest

from limits369 import bound,vs_three


class LimitTests(unittest.TestCase):
    def test_exact_on_all_small_histories(self):
        options=list(product((0,1,2),repeat=2))
        for rows in product(options,repeat=3):
            r=bound(rows)
            scores=[sum(vs_three(rows,choice)["matches_by_round"]) for choice in options]
            self.assertEqual(max(scores),r["max_matches_one_fixed_per_input"])
            self.assertEqual(sum(sum(a==b for a,b in zip(rows[i],rows[j]))
                                 for i,j in ((0,1),(0,2),(1,2))),r["pairwise_equal"])

    def test_whole_answers_only(self):
        rows=[[(1,2),(3,3)],[(1,3),(3,3)],[(2,3),(3,3)]]
        self.assertEqual(bound(rows)["max_matches_one_fixed_per_input"],4)
        self.assertEqual(vs_three(rows,[(2,2),(3,3)]),
                         dict(matches_by_round=[1,1,1],unanimous_matched=1,outside_three=1))
        with self.assertRaises(ValueError):
            vs_three(rows,[(2,2)])

    def test_bad_history(self):
        for rows in ([],[[],[],[]],[[0],[0],[0,1]],[[0],[0]]):
            with self.assertRaises(ValueError):
                bound(rows)


if __name__=="__main__":
    unittest.main()
