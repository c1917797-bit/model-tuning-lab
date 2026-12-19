import unittest
from math import gcd
import zone_paths as z


class ZoneTests(unittest.TestCase):
    def test_fractional_rows(self):
        for n in z.PROBED:
            m=[z.zone(i,n) for i in range(n)]
            self.assertEqual(m.count(None),12-gcd(n,12))
            self.assertEqual(set(m)-{None},set(range(12)))

    def test_preserve_prompt_position(self):
        a=z.assignments([(16128,10,596,7200),(16138,12,0,124)])
        b=z.assignments([(16128,10,598,7200)])
        r=z.compare(a,b)
        self.assertEqual((r["comparable"],r["changed"],r["changed_same_probed_n"]),(10,2,2))
        self.assertEqual(z.compare(a,a)["any_change"],0)
        self.assertEqual(z.compare(a,{})["comparable"],0)
        with self.assertRaises(ValueError):
            z.assignments([(3,1,1,7200),(3,1,2,7200)])
