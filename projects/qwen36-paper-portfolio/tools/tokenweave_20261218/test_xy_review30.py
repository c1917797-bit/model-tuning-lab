"""Negative tests for the independent sweep auditor."""
from unittest import TestCase
import xy_review30 as r


class Review(TestCase):
    def test_signed_bits(self):
        for v in (dict(finite=True,bf16_mismatches=1,exact=True),
                  dict(finite=False,bf16_mismatches=0,exact=True)):
            with self.assertRaises(ValueError):
                r.exact(v)

    def test_effective_rows_and_interval(self):
        row={"k":64,"m":17,"n":128}
        good=dict(device_ms=[1.,3.,5.,4.],median_ms=3.5,useful_flops=2*17*128*64)
        self.assertEqual(r.clock(good,row,4),3.5)
        for key,bad in (("useful_flops",2*128*128*64),("median_ms",2.),("device_ms",[2.])):
            with self.assertRaises(ValueError):
                r.clock(dict(good,**{key:bad}),row,4)

    def test_incomplete(self):
        for kw in (dict(complete=False),dict(complete=True,quick=True)):
            with self.assertRaises(ValueError):
                r.audit(kw)
