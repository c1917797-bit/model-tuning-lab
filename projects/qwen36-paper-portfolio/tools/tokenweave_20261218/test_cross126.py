"""S126 offline state controls."""
import unittest
import cross126 as r
from test_read123 import row


class Cross(unittest.TestCase):
    def test_isolated_names(self):
        a,b,c=row(2),row(3),row(4)
        c["states"][0][3]="8"*64
        counts,first={},{}
        r.score([a,b,c],1,{42},counts,first)
        self.assertEqual(set(first),{"A60_B126","B123_B126"})
        self.assertEqual(counts["A60_B123"]["diff"],0)
        self.assertEqual(r.prev.NAMES,("A60","B109","B123"))

    def test_missing_event_even_with_all_outputs(self):
        comp=dict(gates=dict(layout=True,events=True,output=True,worker_order=True),
                  matched_warmup=1024,matched_measured=16384,measured_exact=32,warm_exact=2)
        d=dict(owner="x",comparison=comp,depth=dict(ok=True),cache=dict(steps=849),
               formal=False,numerical_gate_passed=False,diagnostic_exit=2)
        r.aligned(d,"x")
        comp["gates"]["events"]=False
        with self.assertRaises(ValueError):
            r.aligned(d,"x")

    def test_separate_native_and_lse(self):
        def layer(i):
            ref=dict(logical_inputs_equal=True,table_equal=False,native=dict(score=[22]),
                     shadow=[[] for _ in range(8)])
            return dict(layer=i,control=dict(a69=ref,a72=ref),native={},finite=True,
                        unique_scores=1,unique_lse=1,lse_shape=[25,6,1],
                        differences=[dict(live=dict(rows=[22],words=1)) for _ in range(8)])
        doc=dict(calls=64,repeat_stable=True,finite=True,
                 ranks=[dict(rank=i,ready=True,layers=[layer(3),layer(11)]) for i in range(4)])
        s=r.report_shadow(doc)
        self.assertEqual(s["live_exact"],0)
        self.assertEqual(s["controls"]["a69"],dict(native_exact=0,exact=64,equal_inputs=8))
        doc["ranks"][-1]["ready"]=False
        with self.assertRaises(ValueError):
            r.report_shadow(doc)


if __name__=="__main__":
    unittest.main()
