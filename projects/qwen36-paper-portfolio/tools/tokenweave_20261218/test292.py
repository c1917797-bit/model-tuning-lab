from copy import deepcopy
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

with patch.object(sys, "path", sys.path.copy()), patch.dict(
        sys.modules, {"receipt264": ModuleType("receipt264")}):
    import control292 as c
    import review292 as v


class TestGate(unittest.TestCase):
    def setUp(self):
        ref = dict(prefill=[[1,26,6], [1,29,2]], exact=384, frozen_lost=[], different=[])
        self.current = dict(profile=64, index=116, wheel=c.prior.WHEEL, proof=dict(cache_tokens=735281,
                            resident=692), versus_AB=[ref], prefill=ref["prefill"], reference="old",
                            correct=[24,23,24], step_exact=[True,False])
        self.previous = deepcopy(self.current)
        self.previous.update(prefill=[[1,26,6],[1,16,15]])
        self.previous["versus_AB"][0].update(exact=356, frozen_lost=[14719],
                                             different=list(range(14699,14727)))
        self.events = [{}, dict(active=True)]

    def witness(self):
        return c.review(self.current, self.previous, self.events)

    def test_target_only_insufficient(self):
        self.assertTrue(self.witness()["shard_witness"])
        self.assertFalse(self.witness()["accepted"])
        self.current["versus_AB"][0].update(exact=383, different=[14740])
        r = self.witness()
        self.assertTrue(r["target_exact"])
        self.assertEqual(r["introduced_vs_264"], 1)
        self.assertFalse(r["shard_witness"])

    def test_must_be_active_same_steps_no_regression(self):
        self.events[1]["active"] = False
        self.assertFalse(self.witness()["shard_witness"])
        self.events[1]["active"] = True
        self.current["step_exact"][0] = False
        self.assertFalse(self.witness()["shard_witness"])
        self.current["step_exact"][0] = True
        self.current["versus_AB"][0]["frozen_lost"] = [14770]
        self.assertFalse(self.witness()["shard_witness"])

    def test_same_ids_require_same_text_and_termination(self):
        before = {i:([3,5], "case", "stop", None) for i in range(14667,15051)}
        peer = deepcopy(before)
        peer[14719] = ([3,5], "case", "length", None)
        peer[14720] = ([3,5], "drift", "stop", None)
        peer[14721] = ([3,6], "case", "stop", None)
        rec = dict(exact=383, different=[14721], frozen_lost=[], frozen_gain=[])
        out = v.compare(before,peer,rec)
        self.assertEqual(out["exact"],381)
        self.assertFalse(out["target_equal"])
        self.assertEqual(out["first"],{14719:None,14720:None,14721:2})
        with self.assertRaises(ValueError):
            v.compare(before,peer,dict(rec, different=[14719]))


if __name__ == "__main__":
    unittest.main()
