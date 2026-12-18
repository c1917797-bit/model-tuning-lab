import random
import unittest
from segment_windows import scan


class Windows(unittest.TestCase):
    def test_self_and_overshoot(self):
        rows=[[a]*64 for a in range(4)]
        self.assertEqual(scan(rows,0)["coverage"][16]["any_other_rows"],0)
        rows[3]=[3]*16+[2]*48
        check=scan(rows,0)["coverage"][32]
        self.assertEqual(check["any_other_rows"],112)
        self.assertEqual(check["warm_rows"],0)

    def test_brute(self):
        gen=random.Random(44)
        rows=[[gen.randrange(3) for _ in range(80)] for i in range(6)]
        rows[2][6:41]=rows[0][31:66]
        rows[4][14:57]=rows[3][2:45]
        for width, actual in scan(rows,2)["coverage"].items():
            for kind in ("warm","any_other"):
                n=hits=0
                for i,row in enumerate(rows[2:],2):
                    union=set()
                    for j in range(2,81-width):
                        if any(row[j:j+width]==r[k:k+width] for b,r in enumerate(rows)
                               if b!=i and (kind!="warm" or b<2) for k in range(2,81-width)):
                            union.update(range(j,j+width))
                    n+=len(union)
                    hits+=bool(union)
                self.assertEqual((n,hits),(actual[kind+"_rows"],actual[kind+"_requests"]))
