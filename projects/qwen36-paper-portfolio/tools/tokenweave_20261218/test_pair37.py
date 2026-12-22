"""Host-only scope checks. No claims on real weights or clocks."""
from copy import deepcopy
import unittest

import pair37 as q
import test_pair36 as fixtures


def fixture():
    x=fixtures.TestPair()
    c,s=x.fixture("C"),x.fixture("Z")
    plan=q.v.choose([7200]*272)
    obs=q.v.sha(q.resident.render(q.v.p.blob(q.v.HERE/"tw_observe.py"),"S",plan))
    s["span"].update(checks=495*4,source=obs)
    s["binding"].update(variant="S",observer=obs,packer=q.v.sha(q.resident.source()))
    s.update(mode="S",layout_roundtrips=4*173,
             selective_receipts=[dict(rank=i,physical=i+2,weights=173,pid=i+44,sha256=str(i)*64)
                                 for i in range(4)])
    return c,s


class TestPair37(unittest.TestCase):
    def test_selective(self):
        c,s=fixture()
        r=q.pair(c,s)
        self.assertEqual(r["wins"],8)
        self.assertEqual(r["checks"],[720,1980])
        self.assertEqual(r["mean_saved_ms"],30)
        self.assertFalse(r["throughput_claim"])
        self.assertTrue(r["time_screen"])
        self.assertTrue(r["ordered_only"])

    def test_partial_or_mismatched(self):
        c,s=fixture()
        for path,val in [(("selective_receipts",0,"weights"),172),
                         (("selective_receipts",3,"pid"),44),
                         (("span","checks"),720),(("span","failures"),[14]),
                         (("binding","packer"),"old"),(("replay_exact",),False),
                         (("span","samples",2,"step"),77),
                         (("span","samples",3,"max_ms"),150)]:
            control=deepcopy(s)
            d=control
            for key in path[:-1]:
                d=d[key]
            d[path[-1]]=val
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                q.pair(c,control)

    def test_checker_shape(self):
        extract=q.resident.audited_extract()
        self.assertEqual(extract.__name__,"extract")
        self.assertEqual(q.resident.CHECKS,495)
