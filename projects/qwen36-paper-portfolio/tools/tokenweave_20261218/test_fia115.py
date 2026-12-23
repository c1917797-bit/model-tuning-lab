"""No NPU. Verify independent summaries and restore checks under all outcomes."""
from copy import deepcopy
import unittest
from test_fia112 import case
import fia115 as f


def fixture(count,errors):
    blocks,scores,ref=case(count,errors)
    for pair in blocks:
        for record in pair:
            base=[False,False,[[20,40],[20,40]]]
            cfg=[bool(record["arm"]),False,base[2]]
            record["proof"]=deepcopy([base,cfg,cfg,base])
    return blocks,scores,ref


class TestRequest(unittest.TestCase):
    def test_bad_candidate(self):
        r=f.summarize(*fixture(1,[(0,1,1)]))
        self.assertFalse(r["contrast"])
        self.assertFalse(r["candidate_screen_exact"])
        self.assertTrue(r["stopped_early"])
        self.assertEqual(r["requested"]["different_from_capture"],1)

    def test_no_contrast(self):
        r=f.summarize(*fixture(128,[]))
        self.assertFalse(r["contrast"])
        self.assertTrue(r["candidate_screen_exact"])
        self.assertFalse(r["device_mode_verified"])
        self.assertFalse(r["performance_credit"])

    def test_default_drift(self):
        r=f.summarize(*fixture(128,[(120,0,45)]))
        self.assertTrue(r["contrast"])
        self.assertFalse(r["numerical_gate_passed"])

    def test_restore(self):
        self.assertIsNot(f.build().__globals__["block"],f.s.block)
        b,s,r=fixture(1,[(0,1,4)])
        b[0][1]["proof"][3][0]=True
        with self.assertRaises(ValueError):
            f.summarize(b,s,r)

    def test_denied_early_stop(self):
        with self.assertRaises(ValueError):
            f.summarize(*fixture(1,[(0,0,4)]))
