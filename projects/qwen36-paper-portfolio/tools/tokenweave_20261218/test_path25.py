import unittest
from path25 import branch
from test_hold25 import history


def pair(a,b):
    return [dict(start=r[0],q=r[1],loc=[r[3:5],s[3:5]]) for r,s in zip(history(a),history(b))]


class Paths(unittest.TestCase):
    def test_select_unbroken_trajectory(self):
        self.assertEqual(branch(pair([20,20,18],[20,20,20])),"pad_anchor")
        self.assertEqual(branch(pair([20,19,18],[2,2,2])),"native")

    def test_no_splice_across_arms_or_segments(self):
        self.assertIsNone(branch(pair([20,19,18],[20,20,18])))
        self.assertIsNone(branch(pair([20,19,18,18,17],[2]*5)))
