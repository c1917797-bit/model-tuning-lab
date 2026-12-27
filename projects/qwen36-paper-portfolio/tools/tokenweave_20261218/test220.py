"""Synthetic step records exercise direction, binding and scoring checks."""
import unittest
from intake220 import category, stats


def batch(n=2, volume=400, decode=2, gap=0, seq="abc", correct=True):
    return (5,"request",[(1,201,0,0),(n,volume,1,decode),(0,0,1,1)],gap,
            [dict(ids=seq,ordinal=5,text="t",finish="stop",correct=correct)])


class IntakeTest(unittest.TestCase):
    def test_second(self):
        a,b = batch(),batch(1,206,seq="xyz",correct=False)
        label,counts,lost = stats(a,b)
        self.assertEqual((label,counts["changed"],lost), ("second_smaller",1,[5]))
        self.assertEqual(stats(b,a)[0], "second_larger")
        self.assertEqual(stats(b,a)[1]["won"], 1)

    def test_do_not_attribute(self):
        a = batch()
        for b in (batch(1,200,gap=896),batch(1,200,decode=1),batch(1,500)):
            self.assertEqual(stats(a,b)[0], "second_other")
        self.assertEqual(stats(a,batch())[0], "identical")
        b = batch()
        b[2][-1] = (0,0,1,2)
        self.assertEqual(category(a,b), "decode_only")
        b[2][0] = (2,405,0,0)
        self.assertEqual(stats(a,b)[0], "start_larger")

    def test_fail_closed(self):
        a = batch()
        with self.assertRaises(ValueError):
            stats(a,batch(correct=False))
        with self.assertRaises(ValueError):
            stats(a,(5,"different",*a[2:]))
        b = batch()
        b[4][0]["ordinal"] = 6
        with self.assertRaises(ValueError):
            stats(a,b)
