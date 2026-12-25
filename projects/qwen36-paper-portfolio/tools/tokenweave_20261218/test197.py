import unittest

from matrix197 import cells
from detail197 import first


class Positions(unittest.TestCase):
    def test_prefix_and_stop(self):
        self.assertIsNone(first([1,2],[1,2]))
        self.assertEqual(first([1,2],[1]),2)
        self.assertEqual(first([], [1]),1)
        self.assertEqual(first([5,2],[5,4]),2)


class Matrix(unittest.TestCase):
    def group(self,shapes,ids):
        frames=[{2:dict(request="r",prefill=v,gap=0)} if v else {} for v in shapes]
        rows=[[dict(ordinal=2,ids=v,text=v,finish="stop")] for v in ids]
        return cells(frames,rows)

    def test_candidate_agrees_with_other_native(self):
        r=self.group([1,2,2,2],"abbb")
        self.assertEqual(r["native"]["different_changed"],1)
        self.assertEqual(r["32"]["other_native_equals_candidate"],1)
        self.assertEqual(r["32"]["prediction_ok"],1)
        self.assertEqual(r["64"]["changed"],0)

    def test_neither(self):
        r=self.group([1,2,2,1],"abcc")
        self.assertEqual(r["32"]["unique_shape_match"],1)
        self.assertEqual(r["32"]["prediction_ok"],0)
        self.assertEqual(r["32"]["other_native_equals_neither"],1)

    def test_unknown_stays_in_denominator(self):
        r=self.group([None,1,1,1],"abba")
        self.assertEqual(r["32"]["unknown_changed"],1)
        self.assertEqual(r["64"]["same_changed"],1)
        self.assertEqual(r["32"]["unique_shape_match"],0)

    def test_reject_request_mismatch(self):
        frames=[{1:dict(request=i,prefill=[2],gap=0)} for i in range(4)]
        with self.assertRaises(ValueError):
            cells(frames,[[dict(ordinal=1)]]*4)
