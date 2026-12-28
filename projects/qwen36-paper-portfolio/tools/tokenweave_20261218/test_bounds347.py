"""Verify the paired optimum by enumerating every compatible short table."""
from collections import Counter
from fractions import Fraction
from itertools import product, combinations_with_replacement
import unittest

from bounds347 import bounds


def attainable(rows):
    vals = {"U":(0,1), "T":(1,), "F":(0,)}
    domains = [[(i,j) for i in vals[a] for j in vals[b] if flag == "!" or i == j]
               for flag,a,b in rows]
    for v in product(*domains):
        d = sum(i for i,j in v)
        yield Fraction(sum(i-j for i,j in v),d), Fraction(sum(i*(1-j) for i,j in v),d)


class Sensitivity(unittest.TestCase):
    def test_exact_on_all_short_tables(self):
        cells = ["="+c+c for c in "TFU"] + ["!"+a+b for a,b in product("TFU",repeat=2)]
        for rows in combinations_with_replacement(cells,4):
            if not any(s[1]=="T" for s in rows):
                continue
            r = bounds(Counter(rows))
            for key, feasible in zip(("worst_net","worst_gross"),zip(*attainable(rows)),strict=True):
                x = r[key]
                self.assertEqual(Fraction(x["numerator"],x["denominator"]),max(feasible),rows)

    def test_boundary_and_unchanged(self):
        r = bounds({"=TT":99,"!TU":1,"=UU":10000})
        self.assertFalse(r["worst_net"]["below_one_percent"])
        self.assertEqual(r["worst_gross"]["pct"],1)
        self.assertTrue(bounds({"=TT":100,"!TU":1})["worst_gross"]["below_one_percent"])

    def test_reject_inconsistent(self):
        for d in ({"=TF":1},{"=TT":False},{"=TT":5,"!UU":-1},{"!UT":4}):
            with self.assertRaises(ValueError):
                bounds(d)


if __name__=="__main__":
    unittest.main()
