"""Synthetic CPU controls for the Q64 cohort, including an independent slow oracle."""
import json
import unittest

import cohort36 as s


def block(start,q,offset,total,split=False,height=None,missing=False):
    return dict(start=start,q=q,total=total,offset=offset,split=split,
                native_height=None if split else (height or total),
                geometry_source="unobserved" if missing else "target")


def probe(i=0,local=0,reduced=0):
    return dict(loc=dict(length=7200,local=i),inputs=[0]*4,local_sums=[local]*4,reduced=reduced)


def paired(first,upstream=None,observed=None,missing=None):
    forecast=dict(first=first,first_missing=missing)
    actual=dict(first_upstream=upstream,first_forecast_probe=observed)
    return s.classify(forecast,actual)


class Signatures(unittest.TestCase):
    def test_interior_and_crossing_rows(self):
        for height in (1,2,7,17,574,896,2304,2688,7176,7180,7187,7314,8064):
            self.assertEqual(s.native(height),tuple(s.scalar(height,i) for i in range(height)))

    def test_packed_matches_scalar(self):
        for height in (7168,7180,7714):
            b=block(0,height,0,height,True)
            ref=[]
            for pos in range(height):
                v=s.pref.point(b,pos)
                ref.append(s.scalar(v["length"],v["local"]))
            self.assertEqual(tuple(ref),s.packed(height))

    def test_intersection_against_slow_oracle(self):
        a=[block(0,7168,8,7176)]
        b=[block(0,717,1,719,height=724),block(717,6451,710,7180,True)]
        result=s.forecast(a,b,7168)
        self.assertEqual(result["first_chunk_start"],0)
        self.assertEqual(result["first_chunk_cut"],717)
        choices=[]
        for pos in range(7168):
            x=s.pref.point(a[0],pos)
            y=s.pref.point(b[0] if pos<717 else b[1],pos)
            if s.p.signature(x)!=s.p.signature(y):
                choices.append(pos)
        self.assertEqual(result["first"],choices[0])
        self.assertEqual(result["changed"],len(choices))
        self.assertEqual(result["changed_known_geometry"],len(choices))
        self.assertEqual(result["missing_geometry"],0)

    def test_height_coverage_gap_and_validation(self):
        a=[block(0,4,0,7200)]
        b=[block(0,4,3600,7200,missing=True)]
        result=s.forecast(a,b,4)
        self.assertEqual(result["first"],0)
        self.assertEqual(result["missing_geometry"],4)
        self.assertEqual(result["changed_known_geometry"],0)
        self.assertIsNone(result["first_known_geometry"])
        for bad in ([block(1,3,0,7200)],[block(0,3,0,7200)],[block(0,4,7197,7200)]):
            with self.assertRaises(ValueError):
                s.forecast(a,bad,4)


class Cohort(unittest.TestCase):
    def test_sparse_coverage_only_after_matching_local_inputs(self):
        a={i:probe() for i in range(5)}
        b={0:probe(),1:probe(3600,reduced=9),2:probe(local=1,reduced=7),
           3:probe(3600),4:probe(reduced=1)}
        report=s.sparse(a,b,range(5),1)
        self.assertEqual(report["first_matched_input_ar"],1)
        self.assertEqual(report["first_upstream"],2)
        self.assertEqual(report["first_forecast_probe"],"all_reduce")
        for label in ("same_equal","changed_equal","changed_different","same_different"):
            self.assertEqual(report["counts"][label],1)
        with self.assertRaises(ValueError):
            s.sparse(a,b,range(5),0)

    def test_classification_separates_hypothesis_and_counterexample(self):
        self.assertEqual(paired(14915),"first_zone_unobserved")
        self.assertEqual(paired(0,7167,"all_reduce"),"first_zone_observed_ar")
        self.assertEqual(paired(0,None,"equal"),"first_zone_observed_equal")
        self.assertEqual(paired(14915,7167),"observed_upstream_before_or_at_first_zone")
        self.assertEqual(paired(7167,7167,"input"),"observed_upstream_before_or_at_first_zone")
        self.assertEqual(paired(None),"no_layer0_signature_change")
        self.assertEqual(paired(14915,7167,None,100),"unknown_geometry_before_first_zone")
        self.assertEqual(paired(None,missing=0),"unknown_geometry_before_first_zone")

    def test_mismatch_groups_and_negative_controls(self):
        def row(diff,missing=False,same_chunks=False):
            return dict(inferred=dict(changed=0,missing_geometry=int(missing)),
                        observed=dict(counts=dict(equal=12),
                                      first_matched_input_ar=None,first_upstream=None),
                        same_chunks=same_chunks,same_history=False,same_hidden=not diff,
                        same_logits=not diff,first_output_change=diff,
                        classification=paired(None,missing=0 if missing else None))
        result=s.cohort({"request-01":row(1,True),"request-02":row(80,False,True),
                         "request-03":row(None,False,True)})
        self.assertEqual(result["different_ids_no_predicted_zone_gap"],["request-02"])
        groups=result["groups"]
        self.assertEqual(groups["different_first_id"]["requests"],1)
        self.assertEqual(groups["different_ids"]["with_missing_geometry"],1)
        self.assertEqual(groups["same_chunks"]["requests"],2)
        self.assertEqual(groups["same_first_hidden"]["requests"],1)
        self.assertEqual(result["probe_counts"]["equal"],36)
        self.assertNotIn("inputs",json.dumps(result))


if __name__=="__main__":
    unittest.main()
