"""Synthetic whole-stream checks. No devices, server or original responses."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import legacy350 as replay
import test_observe291 as fixture


class TestArchivedComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Pair.setUpClass()
        cls.left, cls.right = fixture.Pair.a, fixture.Pair.b
        for arm in (cls.left,cls.right):
            arm["sample"]["arm"]["summary"]["plan_sha256"] = "synthetic-entry"

    def paired(self, right=None, depth=None):
        right = self.right if right is None else right
        b = right["sample"]["arm"]
        ctx = SimpleNamespace(length=65536 if depth is None else 32768,
                              old=self.left, state=fixture.probe.state, cache=fixture.probe.cache,
                              sample=lambda *_: right["sample"],
                              depth=depth[0] if depth else None,
                              transition=(lambda *_: depth[1]) if depth else None)
        with patch.object(replay,"bind",return_value=b), \
             patch.object(fixture.probe.cache,"audit",return_value=right["cache"]):
            return replay.compare(ctx,"Bobs")

    def test_exact_committed_and_unused(self):
        result = self.paired()
        self.assertTrue(result["original_exact"])
        self.assertTrue(result["observed_exact_with_depth_accounting"])
        self.assertEqual(result["sample"]["comparable_committed"],34*512)
        self.assertEqual(result["same_http_requests"],32)
        self.assertEqual(result["same_widths"],32)
        self.assertEqual(result["candidate"]["cache_hashes"],512*result["candidate"]["steps"])
        self.assertFalse(any(result[k] for k in ("free_schedule","formal","full_model_state",
                                               "draft_model_state","graph_internals","untouched_cache")))

    def test_hidden_drift_at_506_even_if_http_matches(self):
        sample = self.right["sample"]
        vals = sample["committed"]["request-28"].copy()
        vals[505] = ("c"*64,vals[505][1])
        changed = dict(sample, committed={**sample["committed"], "request-28":vals})
        result = self.paired(dict(self.right,sample=changed))
        self.assertEqual(result["same_http_requests"],32)
        self.assertEqual(result["sample"]["first_difference"]["position"],506)
        self.assertEqual(result["sample"]["first_difference"]["fields"],["hidden"])
        self.assertTrue(result["active_writes_equal"])
        self.assertFalse(result["original_exact"] or result["observed_exact_with_depth_accounting"])

    def test_one_cache_write_and_missing_rank(self):
        ranks = [x.copy() for x in self.right["cache"]["ranks"]]
        ranks[2][89] = ranks[2][89]._replace(states=bytes(4095)+b"1")
        changed = dict(self.right,cache=dict(self.right["cache"],ranks=ranks))
        result = self.paired(changed)
        self.assertTrue(result["sample"]["ordered_exact"])
        self.assertEqual(result["cache"]["first_difference"],
                         dict(step=90,rank=2,field="v",layer=63))
        self.assertFalse(result["active_writes_equal"] or result["observed_exact_with_depth_accounting"])
        ranks.pop()
        with self.assertRaises(ValueError):
            self.paired(changed)

    def test_depth_accounting_keeps_original_decision(self):
        # The synthetic transitions stand in for depth62.audit. These checks cover
        # only separation of verdicts, not actual 896-token hardware transitions.
        verified = dict(block_size=896,ok=True,same_reset_locations=True,
                        totals=dict(explained_resets=136,unexplained=0))
        bad = dict(verified,ok=False,totals=dict(explained_resets=135,unexplained=1))
        with patch.dict(self.left["cache"]["summary"],prior_depth_exact=False), \
             patch.dict(self.right["cache"]["summary"],prior_depth_exact=False):
            q64 = self.paired()
            self.assertFalse(q64["depth_accounted"] or q64["observed_exact_with_depth_accounting"])
            q32 = self.paired(depth=(verified,verified))
            self.assertFalse(q32["original_exact"] or q32["cache"]["prior_depth_exact"])
            self.assertTrue(q32["active_writes_equal"] and q32["observed_exact_with_depth_accounting"])
            for pair in ((verified,bad),(bad,verified)):
                result = self.paired(depth=pair)
                self.assertFalse(result["original_exact"] or result["observed_exact_with_depth_accounting"])

    def test_failure_on_missing_committed_rows(self):
        with patch.dict(self.right["sample"]["summary"],committed=17407):
            with self.assertRaisesRegex(ValueError,"full long coverage"):
                self.paired()


if __name__ == "__main__":
    unittest.main()
