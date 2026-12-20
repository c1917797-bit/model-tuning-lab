from collections import Counter
import copy
import unittest

import single25 as serial
import mergesolo25 as merge


class Evidence(unittest.TestCase):
    def test_equal_placement_changed_by_history(self):
        def side(delta):
            return dict(native="a"*64,checks={k:dict(sha=("b" if delta else "a")*64,
                        delta=dict(values=delta)) for k in ("one","two")})
        changed=dict(values=1)
        item=dict(norm="d"*64,arms=dict(A=side(1),R=side(0)),
                  paired=dict(one=changed,two=changed,native=dict(values=0)),
                  row=dict(key="request-24",start=57344,sides=dict(
                      A=dict(one=2,two=2),R=dict(one=0,two=0))))
        def stats(d):
            out={"held":{k:Counter() for k in ("one","two")}}
            serial.tally(d,out,[],2,None)
            return out["held"]["two"]
        r=stats(item)
        self.assertEqual((r["changed_equal_control"],r["broken"],r["stable_before"],
                          r["stable_after"],r["changed_sides"]),(1,1,1,0,1))
        bad=copy.deepcopy(item)
        bad["row"]["sides"]["A"]["two"]=0
        with self.assertRaisesRegex(ValueError,"native delta"):
            stats(bad)

    def test_unpaired_does_not_count_as_stable(self):
        z=dict(native="a"*64,checks={k:dict(sha="a"*64,delta=dict(values=0))
                                    for k in ("one","two")})
        item=dict(norm="d"*64,arms={"A":z},paired={},
                  row=dict(key="request-09",start=0,sides=dict(A=dict(one=2,two=0))))
        counts={"held":{k:Counter() for k in ("one","two")}}
        serial.tally(item,counts,[],1,None)
        self.assertEqual(counts["held"]["one"]["selected_sides"],1)
        self.assertNotIn("pairs",counts["held"]["one"])

    def test_local_scope(self):
        self.assertEqual((merge.KEYS,merge.RANK),(("norm2","q"),3))
        self.assertEqual(len(merge.FRAMES)*len(merge.KEYS)*len(merge.ARMS)*
                         (merge.BURST+merge.N),480)
