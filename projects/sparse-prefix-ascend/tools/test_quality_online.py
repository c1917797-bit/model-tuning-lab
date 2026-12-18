"""Online plans should only see past overlaps and respect the current request size."""
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from quality_online import evaluate
from quality_one_slot import estimate,select


class OnlineTest(unittest.TestCase):
    def test_exact_offset(self):
        for seed in range(50):
            g=random.Random(seed)
            h={i:g.random() for i in range(10)}
            for end in (10,16,128):
                opt=select(h,end)
                self.assertLessEqual(opt,end-8)
                score=lambda i:(end-i)*sum(h[v] for v in h if v<=i)
                self.assertAlmostEqual(score(opt),max(map(score,range(end-7))))

    def test_retention(self):
        a,b=((tuple([x]*2050),1800) for x in (11,12))
        self.assertEqual(evaluate([a,b,a],1)["reused"]["block"],0)
        self.assertEqual(evaluate([a,b,a],2)["reused"]["block"],2048)

    def test_unrelated(self):
        rows=[(tuple([x]*2048),1800) for x in range(12)]
        self.assertFalse(sum(estimate(rows)["reused"].values()))
        self.assertFalse(sum(evaluate(rows,35)["reused"].values()))

    def test_shallow(self):
        rows=[(tuple([0]*1400+[x]*650),1400) for x in range(3)]
        self.assertEqual(estimate(rows)["reused"]["document"],2560)
        self.assertEqual(evaluate(rows,1)["reused"]["block"],2560)
        self.assertEqual(evaluate(rows,1)["reused"]["tail"],0)


if __name__=="__main__":
    unittest.main()
