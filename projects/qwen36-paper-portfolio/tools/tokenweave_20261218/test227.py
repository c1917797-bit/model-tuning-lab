import unittest
from bound227 import classify
from quality227 import verdict


class Paired(unittest.TestCase):
    def test_net_gain_does_not_clear_regressions(self):
        x=verdict(14042,13197,[1138,1139],[2122,14735])
        self.assertEqual(x["gained"],3)
        self.assertFalse(x["score_nonregression"])
        self.assertFalse(x["ids_exact"])

    def test_exact(self):
        self.assertTrue(verdict(164,164,[160,160],[])["score_nonregression"])
        self.assertIsNone(verdict(128,128,[0,0],[])["relative_loss_pct"])

    def test_impossible(self):
        for bad in [(10,10,[9,8],[1]),(10,9,[9,9],[1]),(10,1,[3,3],[2,2]),
                    (10,0,[7,4],[1,2]),(0,0,[0,0],[])]:
            with self.assertRaises(ValueError):
                verdict(*bad)


class NativeSpread(unittest.TestCase):
    def test_vote_bound(self):
        for values,lo in [(["a","a","a"],0),(["a","b","a"],1),(["a","b","c"],2)]:
            row=classify(values,["a"]*3)
            self.assertEqual(row["min_fixed_misses"],lo)
            self.assertLessEqual(lo,row["paired_misses"])

    def test_stable_and_unsupported(self):
        row=classify(["ab"]*3,["ac","cb","ab"])
        self.assertEqual(row["stable_first"],[2,1])
        self.assertEqual(row["outside_native"],2)
        with self.assertRaises(ValueError):
            classify(["ab"]*2,["ab"]*3)
