import unittest

from cut193 import describe, second


class Cut(unittest.TestCase):
    def setUp(self):
        self.items=[[0]*i for i in [3,2,4,3,7]]
        self.full={"gap":0,"prefill":[(1,3,0,0),(2,6,1,2),(2,10,3,5)]}
        self.short={"gap":0,"prefill":[(1,3,0,0),(1,2,1,2),(3,14,2,4)]}

    def test_limit_includes_decode_and_accepts_exact_fit(self):
        self.assertEqual(second(self.items,self.full,8),(1,2,2))
        self.assertEqual(second(self.items,self.short,8),(1,1,2))
        self.assertIsNone(second(self.items,self.full,7))

    def test_direction(self):
        self.assertEqual(describe(self.items,self.full,self.short,8),"B_short_only")
        self.assertEqual(describe(self.items,self.short,self.full,8),"A_short_only")
        self.assertEqual(describe(self.items,self.full,self.full,8),"same")
        self.assertEqual(describe(self.items,self.full,self.short,11),"other")

    def test_guards(self):
        self.assertEqual(describe(self.items,self.full,dict(self.short,gap=896),8),"other")
        self.assertEqual(describe(self.items,self.full,dict(self.short,prefill=[(2,5,0,0)]),8),"first")
        self.assertIsNone(second(self.items[::-1],self.full,8))
        self.assertIsNone(second(self.items,dict(self.full,prefill=[(1,3,0,0)]),8))
