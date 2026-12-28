import unittest

from prefix332 import choose, lcp


class PrefixTest(unittest.TestCase):
    def test_select_only_strict_two_way(self):
        x = [[1],[1,1,1],[1,1,2],[1,2,1],[1,2,2]]
        self.assertEqual(choose(x,12),("two_prefix_groups",2))
        self.assertEqual(choose(x,11),("no_fit",None))
        self.assertEqual(choose(x,14),("fits",None))
        self.assertEqual(lcp([0,2],[0,2,4]),2)

    def test_no_tie_break(self):
        x = [[i, i, i] for i in range(5)]
        self.assertEqual(choose(x,12),("no_unique_boundary",None))
        x = [[9], [9,1,1], [1,1,1], [1,1,2], [1,1,3]]
        self.assertEqual(choose(x,12),("singleton",None))
        self.assertEqual(choose(x+[[1]*896]),("outside",None))


if __name__=="__main__":
    unittest.main()
