import unittest

import wall65 as w


class TestBudget(unittest.TestCase):
    rows = [(0,1,100,0,0,200.), (1,1,12,0,0,11.), (2,1,7196,2,4,50.),
            (3,1,7195,2,4,21.), (4,0,0,2,4,13.), (5,0,0,2,3,7.)]

    def read(self, rows=None, wall=0.105):
        return w.partition(self.rows if rows is None else rows, 5, 100, 14403, wall)

    def test_components(self):
        r = self.read()
        self.assertEqual(list(r["counts"].values()), [1]*5)
        self.assertAlmostEqual(r["seconds"]["outside"], .003)
        self.assertAlmostEqual(r["mixed_s"], .071)
        self.assertAlmostEqual(r["decode_s"], .02)
        self.assertEqual((r["first_step"],r["last_step"]), (1,5))

    def test_warmup_and_count(self):
        for args in [(5,101,14403),(5,100,14402),(4,112,14391),(6,0,14503)]:
            with self.assertRaises(ValueError):
                w.partition(self.rows,*args,.5)

    def test_geometry(self):
        for last in [(5,0,0,2,5,7.), (6,0,0,2,3,7.), (5,1,0,2,3,7.),
                     (5,0,0,2,1,7.), (5,0,0,2,3,float("nan")), (5,0,0,2,3,0.)]:
            with self.assertRaises(ValueError):
                self.read(self.rows[:-1]+[last])

    def test_residual(self):
        for wall in (.1,float("inf")):
            with self.assertRaises(ValueError):
                self.read(wall=wall)

    def test_ambiguous_mixed(self):
        rows = list(self.rows)
        rows[2] = (2,29,7196,2,4,50.)
        with self.assertRaises(ValueError):
            self.read(rows)
