"""Control-flow tests only. No claims about real workers."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import guard_order23 as guard


class GuardedReplay(unittest.TestCase):
    def result(self,counts=None,n=96,drift=False,original=True):
        arm=dict(first=["X"],dispatched=["Y" if drift else "X"])
        receipt=((arm,None,None),guard.REQUIRED if counts is None else counts)
        def compare(ctx,source,owner):
            return dict(gates=dict(output=original),vtc22=dict(fallback_per_rank={"unverified_shape":n}))
        with patch.object(guard,"guarded",return_value=receipt),patch.object(guard.replay,"compare",compare):
            return guard.compare(NS(keys=["a","b","X"]),None,None,None)

    def test_both_shapes_and_order(self):
        self.assertTrue(self.result()["replay_exact"])
        self.assertFalse(self.result(drift=True)["replay_exact"])

    def test_coverage_cannot_waive_numerical_rejection(self):
        d=self.result(original=False)
        self.assertTrue(d["gates"]["two_rejections"])
        self.assertFalse(d["replay_exact"])

    def test_counts_are_insufficient_without_shapes(self):
        self.assertFalse(self.result(counts={"20,4480,0,20":96})["replay_exact"])
        self.assertFalse(self.result(counts={"20,4480,0,20":48,"18,896,0,18":48})["replay_exact"])
        self.assertFalse(self.result(n=144)["replay_exact"])

    def test_guard_and_original_site_are_distinct(self):
        self.assertEqual({k for k in guard.s.SITE if guard.s.SITE[k]!=guard.g.SITE[k]},
                         {"vtc22.py","tw_live.py"})
        self.assertNotEqual(guard.MANIFEST,guard.s.STACK)
        self.assertNotEqual(guard.GV,guard.RA)
