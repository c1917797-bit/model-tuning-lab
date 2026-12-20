from pathlib import Path
import json
import unittest

import row25


class RowTests(unittest.TestCase):
    def test_padding_and_rotation(self):
        for d in range(65):
            for mode in row25.RULES:
                off,h,r=row25.policy(mode,d,7168+d,7168)
                self.assertGreaterEqual(off,d)
                self.assertEqual(h,off+7168)
                self.assertTrue(0<=r<16)
                self.assertLessEqual(h,8064)
                if mode.startswith("ceil"):
                    self.assertEqual(off%int(mode[4:]),0)
                if mode.startswith("roll"):
                    self.assertEqual(off,d)
                    self.assertEqual((off+r)%int(mode[4:]),0)
        self.assertEqual(row25.policy("ceil4",18,7186,7168),(20,7188,0))
        self.assertEqual(row25.policy("roll4",18,7186,7168),(18,7186,2))

    def test_untouched(self):
        for d,m,n in ((65,7233,7168),(20,7189,7168),(18,7186,256),(0,128,128)):
            for mode in row25.RULES:
                self.assertEqual(row25.policy(mode,d,m,n),(d,m,0))
        with self.assertRaises(ValueError):
            row25.policy("native",25,7188,7168)

    def test_partition(self):
        self.assertEqual(row25.runs([1,1,1,0,1]),[[0,3,1],[3,4,0],[4,5,1]])
        self.assertEqual(row25.runs([]),[])

    def test_prior_receipt_labels(self):
        prior=Path(__file__).resolve().parents[4]/".agents/experiments/exp-20261220-tokenweave-state.yaml"
        if not prior.is_file():
            self.skipTest("repository only")
        data=json.loads(prior.read_bytes())
        self.assertEqual(data["switch_diagnostic"]["earliest"]["request-28"],[51949,1,14,49280])
        self.assertEqual(data["q32"]["verify"]["exact"],19)
        self.assertEqual(data["formal_pairs"],{"q32":0,"q64":0})
