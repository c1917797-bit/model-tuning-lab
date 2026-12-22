"""Synthetic partition controls. No model or device access."""
import unittest
import zones35 as z


class Anchors(unittest.TestCase):
    def setUp(self):
        self.keys=[f"request-{i:02}" for i in range(32)]
        self.pos=list(range(12))
        def one():
            return dict(inputs=[0]*4,local_sums=[0]*4,reduced=0,
                        loc=dict(row=0,total=7200,local=0,length=7200,split=False))
        self.a={(k,i):one() for k in self.keys for i in self.pos}
        self.b={key:one() for key in self.a}

    def run_case(self):
        return z.classify(self.a,self.b,self.keys,{"request-13"},self.pos)

    def test_links(self):
        v=self.b["request-13",0]
        v["loc"].update(row=3600,local=1200,length=2400,split=True)
        v["reduced"]=1
        self.b["request-13",1]["inputs"][0]=1
        self.b["request-14",1]["local_sums"][0]=1
        d=self.run_case()
        self.assertEqual(d["first_observed"],dict(equal=381,input=1,local_projection=1,all_reduce=1))
        self.assertEqual(d["first_row_zones"]["changed_zone_changed_sum"],1)
        self.assertEqual(d["first_row_vs_full_ids"]["all_reduce_ids_changed"],1)
        self.assertEqual(d["split_vs_unpadded_estimate"],dict(match=1))

    def test_zone_not_a_verdict(self):
        self.b["request-15",0]["reduced"]=1
        self.b["request-16",0]["loc"].update(row=3600,local=3600)
        d=self.run_case()
        self.assertEqual(d["first_row_zones"]["same_zone_changed_sum"],1)
        self.assertEqual(d["first_row_zones"]["changed_zone_same_sum"],1)

    def test_missing_coverage(self):
        self.pos.pop()
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            self.run_case()


if __name__=="__main__":
    unittest.main()
