import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import admit116 as a


def side():
    first={k:dict(worker=i,history=[(0,8064)],prompt=i) for i,k in enumerate(a.MEASURED)}
    trace=[dict(key=k,first_write_ns=17+i,last_write_ns=64+i) for i,k in enumerate(a.MEASURED)]
    return NS(trace=trace,first=first,layout=[[(0,0,8064,0)]])


class Test116(unittest.TestCase):
    def test_reverse(self):
        out=a.order(a.MEASURED,a.MEASURED[::-1])
        self.assertEqual(out,dict(equal=0,first_difference=1,inversions=496))

    def test_missing(self):
        with self.assertRaises(a.f.Invalid):
            a.order(a.MEASURED,a.MEASURED[:-1])

    def test_ties(self):
        x,y=side(),side()
        y.trace[2]["last_write_ns"]=y.trace[1]["last_write_ns"]
        out=a.compare(x,y)
        self.assertIsNone(out["order_between_runs"]["last"])
        self.assertIsNone(out["order_within_run"][1]["last"])
        self.assertEqual(out["order_between_runs"]["engine"]["equal"],32)

    def test_first_tail(self):
        x,y=side(),side()
        y.layout.append([(0,8064,1792,0)])
        self.assertEqual(a.compare(x,y)["first_different_step"],2)

    def test_trees(self):
        x,y=side(),side()
        for z in (x,y):
            z.rows={k:dict(ids=[1]*512,request=k) for k in a.MEASURED}
            z.proj={(k,0):dict(inputs=2,local_sums=2,reduced=3,loc=4) for k in a.MEASURED}
        y.proj[a.MEASURED[0],0]["loc"]=1
        y.proj[a.MEASURED[0],0]["reduced"]=4
        y.rows[a.MEASURED[0]]["ids"][511]=2
        y.proj[a.MEASURED[1],0]["inputs"]=3
        with patch.object(a.tree,"pair",return_value=dict(exact_512=31)):
            out=a.compare_trees(x,y,NS(signature=lambda loc,classes:loc),None)["at_zero_groups"]
            self.assertEqual(out["different_tree_different_output"]["exact_512"],0)
            self.assertEqual(out["same_tree_same_output"]["exact_512"],30)
            self.assertEqual(out["upstream_changed"]["count"],1)
