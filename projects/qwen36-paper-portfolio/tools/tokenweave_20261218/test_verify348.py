"""Deployment tests on the exact archived wheel. No accelerators needed."""
from copy import deepcopy
import json
import unittest

import threshold337 as f
import verify348 as v


class Verify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wheel = (f.ROOT/f.PACKAGE).read_bytes()
        cls.details = json.loads((f.ROOT/"projects/qwen36-paper-portfolio/reports/Q38_WEAVE_020_COUNTS.json").read_bytes())
        cls.report = f.audit()

    def test_six_raw_rounds(self):
        for k,name in [("32",f.FORMAL32), ("64",f.FORMAL)]:
            p = f.read(f.ROOT,name)["q"+k]["pairs"]
            self.assertEqual(self.details["rounds"][k],
                             [[{s:arm["metrics"][s] for s in ("wall_ns",*v.LATENCIES)} for arm in pair]
                              for pair in p])
        r = v.verify(self.wheel,self.details,self.report)
        self.assertTrue(r["delivery_pass"])
        self.assertFalse(r["free_token_lossless"])
        for k,loss in [("32",59/11178), ("64",94/11217)]:
            x = r["profiles"][k]
            self.assertAlmostEqual(x["diagnostic_only"]["worst_net_pct"],100*loss)
            self.assertLess(x["diagnostic_only"]["worst_gross_pct"],1)

    def test_reject_substitution(self):
        report = deepcopy(self.report)
        report["profiles"]["32"]["tasks"]["MMLU"]["lost"] = []
        detail = deepcopy(self.details)
        detail["rounds"]["64"][2] = detail["rounds"]["64"][0]
        for w,d,r in [(self.wheel,self.details,report), (b"",self.details,self.report),
                      (self.wheel,detail,self.report)]:
            with self.assertRaises(ValueError):
                v.verify(w,d,r)

    def test_no_rounding(self):
        row = deepcopy(self.report["profiles"]["32"])
        row["tasks"]["MMLU"].update(baseline=100,candidate=99,lost=[1],gained=0,relative_loss_pct=1,
                                   below_one_percent=False)
        row["delivery_pass"] = False
        self.assertFalse(v.profile(row,self.details["rounds"]["32"])["delivery_pass"])


if __name__ == "__main__":
    unittest.main()
