import unittest
from unittest.mock import patch
import state154 as check


class StateAdmission(unittest.TestCase):
    def pair(self):
        return [dict(sample={},cache={},direct=d,same=32) for d in (0,13440)]

    def test_equal_ids_do_not_replace_writes(self):
        s=dict(ordered_exact=True,comparable_committed=17408,committed=17408,
               committed_exact=True,bonus_exact=True)
        with patch.object(check.state,"compare",return_value=s),patch.object(
                check.cache,"compare",return_value=dict(exact=False)) as cache:
            pair=self.pair()
            self.assertFalse(check.compare(*pair)["same_order_observed_state_pass"])
            cache.return_value["exact"]=True
            r=check.compare(*pair)
            self.assertTrue(r["same_order_observed_state_pass"])
            self.assertFalse(r["free_pair"] or r["formal"] or r["lossless"] or r["timing_credit"])
            for name in s:
                with self.subTest(field=name),patch.dict(s,{name:0}):
                    self.assertFalse(check.compare(*pair)["same_order_observed_state_pass"])
            pair[1]["direct"]=0
            self.assertFalse(check.compare(*pair)["same_order_observed_state_pass"])

    def test_wrong_output_and_unequal_warmup(self):
        with patch.object(check.state,"compare",return_value=dict(
             ordered_exact=True,comparable_committed=17408,committed=17408,
             committed_exact=True,bonus_exact=True)),patch.object(
             check.cache,"compare",return_value=dict(exact=True)):
            arms=self.pair()
            arms[0]["same"]=31
            self.assertFalse(check.compare(*arms)["same_order_observed_state_pass"])
