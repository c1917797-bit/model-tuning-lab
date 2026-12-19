from copy import deepcopy
import unittest
from invariance21 import summarize


class FourNative(unittest.TestCase):
    def setUp(self):
        self.base = [dict(request=str(i), cached=16128, ids=[0]*512) for i in range(34)]
        self.arms = {k:deepcopy(self.base) for k in ("A1","A2","F1","F2")}

    def test_require_exact_prior_prefix(self):
        self.arms["F1"][2]["ids"][6:8] = [1,2]
        self.base[2]["ids"][7] = 2
        self.base[3]["ids"][7] = 2
        self.base[4]["ids"][7] = 2
        self.arms["F1"][4]["ids"][7] = 2
        result = summarize(self.arms, self.base)
        self.assertEqual(result["observed"]["same_across_four"], 30)
        self.assertEqual(result["observed"]["candidate_diff_despite_stable"], 1)
        self.assertEqual(result["first_token_witnesses"], {"unwitnessed":2,"preconnect_only":1})
        self.assertEqual(result["differences"][1]["first"], 8)
        self.assertTrue(result["differences"][1]["stable_across_four"])
        self.assertFalse(result["numerical_gate_passed"])

    def test_changed_request_rejected(self):
        self.base[3]["request"] = "alien"
        with self.assertRaises(ValueError):
            summarize(self.arms, self.base)
