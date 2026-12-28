from types import SimpleNamespace
import unittest

import shift351 as check


class Locations(unittest.TestCase):
    def arrays(self,idx=0):
        rows = [("a",33151,2,1), ("b",33152,2,1)]
        contexts = [(rows,"hash",[(0,2),(0,2)])]
        ranks = [[SimpleNamespace(layout="hash",depths=(1,2) if idx==0 else (2,1))] for _ in range(4)]
        return contexts,ranks

    def test_equal_counts_different_slots(self):
        x,y = (check.points(*self.arrays(i)) for i in [0,1])
        self.assertTrue(check.compare(x,x)["same_locations"])
        r=check.compare(x,y)
        self.assertEqual(r["native"]["total"],4)
        self.assertEqual(r["candidate"]["events"],1)
        self.assertFalse(r["same_locations"])
        self.assertEqual(r["native_only"],4)
        self.assertFalse(r["changes_original_result"])

    def test_missing_rank_or_misaligned(self):
        ctx,ranks = self.arrays()
        with self.assertRaises(ValueError):
            check.points(ctx,ranks[:3])
        ranks[3][0].depths=(2,2)
        with self.assertRaises(ValueError):
            check.points(ctx,ranks)
        ranks[1][0].layout="unknown"
        with self.assertRaises(ValueError):
            check.points(ctx,ranks)


if __name__=="__main__":
    unittest.main()
