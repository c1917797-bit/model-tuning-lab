import unittest
from shapes239 import possible


class Eligibility(unittest.TestCase):
    def test_allowed_shapes_are_only_a_superset(self):
        self.assertTrue(possible([(1,7166,1,2)]))
        self.assertTrue(possible([(2,8060,2,4)]))
        for t in [(1,7168,0,0),(0,0,1,2),(1,7164,1,2),(1,7167,1,2),(1,8064,1,2)]:
            self.assertFalse(possible([t]))
