"""Only check the order hypothesis and gate. Never use data outside yyp."""
import unittest
from copy import deepcopy
import native152 as n


class Control(unittest.TestCase):
    def setUp(self):
        self.a={k:[1]*512 for k in n.w.f.KEYS}
        self.b=deepcopy(self.a)
        for k,pos in n.SPLITS.items():
            self.b[k][pos-1]=2

    def test_equal_output_is_not_lossless(self):
        r=n.assess(self.a,self.b,self.b)
        self.assertTrue(r["identical_outputs"] and r["same_splits"])
        self.assertEqual(r["reproduced_512"],10)
        self.assertFalse(r["lossless"] or r["formal"] or r["free_pair"] or r["state_equivalence"])

    def test_matching_first_split_is_not_enough(self):
        x=deepcopy(self.b)
        x["request-13"][-1]=3
        r=n.assess(self.a,self.b,x)
        self.assertTrue(r["same_splits"])
        self.assertFalse(r["identical_outputs"])
        self.assertEqual(r["reproduced_512"],9)

    def test_other_baseline(self):
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            n.assess(self.b,self.b,self.a)
