"""Synthetic CPU controls for the Q64 geometry reader. No service or device."""
from copy import deepcopy
import json
import unittest

import prefix36 as s

ERRORS = (ValueError,RuntimeError,AssertionError)
SECRET = "private-"+"x"*64


def observation(candidate=False,sizes=None,other=False):
    sizes = sizes or [7168]*9+[1024]
    frames,probes,history = [],{},[]
    start = 0
    for step,n in enumerate(sizes,1):
        previous = [(SECRET+"decode",s.LENGTH,2,1)]
        if candidate:
            previous.append((SECRET+"decode2",s.LENGTH,2,1))
        if other and step==1:
            previous.append((SECRET+"other",0,1,0))
        slot = len(previous)
        offset = sum(row[2] for row in previous)
        frame = previous+[(SECRET,start,n,0)]
        entries,total,eligible = s.p.fx._plan23([row[:3] for row in frame])
        frames.append(frame)
        history.append((start,n,slot,offset,total,len(frame)))
        for row in entries:
            split = candidate and eligible
            i = row["row"]
            a,b,c = s.p.inverse(total)[i] if split else (0,i,total)
            loc = dict(step=step,total=total,split=split,piece=a,local=b,
                       length=c,**{k:row[k] for k in ("slot","row","start","q")})
            key = "other" if row["key"]!=SECRET else s.KEY
            probes[key,row["pos"]] = dict(loc=loc,inputs=[SECRET]*4,
                local_sums=[SECRET+"sum"]*4,reduced=SECRET+"ar")
        start+=n
    assert start==s.LENGTH
    first = dict(prompt=SECRET,request=SECRET+"payload",history=history,
                 step=len(frames),start=start-n,q=n,slot=slot,offset=offset,
                 query_rows=total,width=len(frame),hidden=SECRET+str(candidate),
                 logits=SECRET+"scores"+str(candidate))
    initial = dict(records={s.KEY:first,"other":dict(prompt=SECRET+"other")})
    return dict(layout=frames),initial,probes


class Prefix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = observation()
        cls.b = observation(True)
        cls.both = s.summarize(cls.a,cls.b)

    def test_equal_anchors_are_not_dense_numerical_evidence(self):
        doc = self.both
        self.assertNotIn(SECRET,json.dumps(doc))
        obs = doc["observed"]
        self.assertEqual(obs["equal_probe_rows"],12)
        self.assertFalse(obs["same_first_hidden"] or obs["same_first_logits"] or obs["same_history"])
        self.assertFalse(doc["formal"] or doc["causal_attribution"] or doc["numerical_approval"])
        inferred = doc["inferred_k64"]
        self.assertEqual(inferred["rows"],65536)
        self.assertEqual(inferred["rows_with_observed_step_geometry"],65536)
        self.assertEqual(inferred["first"]["different_row"],0)
        self.assertEqual(inferred["counts"]["different_row"],65536)
        self.assertEqual(inferred["counts"]["different_chunk"],0)
        self.assertGreater(inferred["counts"]["different_signature"],0)
        first = inferred["first"]["unprobed_signature_known_geometry"]
        self.assertNotIn(first,s.ANCHORS)
        self.assertEqual(first,inferred["intersections"][0]["example"]["position"])
        self.assertFalse(obs["blocks"]["A"][0]["split"])
        self.assertTrue(obs["blocks"]["B"][0]["split"])
        self.assertFalse(obs["blocks"]["B"][-1]["split"])

    def test_crossed_chunk_boundaries_and_no_witness(self):
        b = observation(True,[1024,6144]+[7168]*8+[1024])
        doc = s.summarize(self.a,b)
        seg = doc["inferred_k64"]["intersections"]
        self.assertEqual([(r["start"],r["end"]) for r in seg[:2]],[(0,1024),(1024,7168)])
        self.assertEqual([(r["A_step"],r["B_step"]) for r in seg[:2]],[(1,1),(1,2)])
        self.assertEqual(doc["inferred_k64"]["counts"]["different_chunk"],7168)
        # One more split leaves a chunk with no first-layer projection probes.
        b = observation(True,[1024,1024,5120]+[7168]*8+[1024])
        seq = s.geometry(b,True)
        self.assertEqual(seq[1]["geometry_source"],"unobserved")
        self.assertEqual(seq[1]["native_height"],1028)
        pair = s.compare_blocks(doc["observed"]["blocks"]["A"],seq)
        self.assertEqual(pair["rows_with_observed_step_geometry"],65536-1024)
        self.assertFalse(pair["intersections"][1]["geometry_observed"])

    def test_other_request_confirms_padded_native_height(self):
        a = observation(False,[1024,1024,5120]+[7168]*8+[1024])
        frame = a[0]["layout"][1]
        frame.append((SECRET+"other",0,1,0))
        h = a[1]["records"][s.KEY]["history"]
        h[1] = (*h[1][:4],1027,3)
        loc = dict(step=2,slot=2,start=0,q=1,total=1027,row=1026,local=1026,
                   split=False,piece=0,length=1032)
        a[2]["other",0] = dict(loc=loc,inputs=[0]*4,local_sums=[0]*4,reduced=0)
        item = s.geometry(a,False)[1]
        self.assertEqual(item["geometry_source"],"other_request")
        self.assertEqual(item["native_height"],1032)
        self.assertEqual(s.point(item,1024),dict(row=2,piece=0,local=2,length=1032))
        self.assertEqual(item["anchors"],[])

    def test_padding_and_signature_order(self):
        a = deepcopy(self.a)
        for pos in (0,7167):
            a[2][s.KEY,pos]["loc"]["length"] = 7200
        block = s.geometry(a,False)[0]
        self.assertEqual((block["native_height"],block["total"]),(7200,7170))
        a[2][s.KEY,0]["loc"]["length"] = 7170
        with self.assertRaises(ERRORS):
            s.geometry(a,False)

    def test_bad_split_piece_or_anchor(self):
        for field in ("piece","local","row","length","slot","total","step"):
            b = deepcopy(self.b)
            b[2][s.KEY,7167]["loc"][field]+=1
            with self.assertRaises(ERRORS):
                s.geometry(b,True)
        b = deepcopy(self.b)
        del b[2][s.KEY,65408]
        with self.assertRaises(ERRORS):
            s.geometry(b,True)

    def test_no_hidden_sampling_failure(self):
        for field in ("inputs","local_sums","reduced"):
            b = deepcopy(self.b)
            anchor = b[2][s.KEY,0]
            if field=="reduced":
                anchor[field] = "changed"
            else:
                anchor[field][3] = "changed"
            with self.assertRaises(ERRORS):
                s.summarize(self.a,b)
        b = deepcopy(self.b)
        b[2][s.KEY,65535]["inputs"].pop()
        with self.assertRaises(ERRORS):
            s.geometry(b,True)

    def test_history_and_first_emission_are_required(self):
        for field in ("history","offset","query_rows","width","step"):
            b = deepcopy(self.b)
            r = b[1]["records"][s.KEY]
            if field=="history":
                r[field].pop()
            else:
                r[field]+=1
            with self.assertRaises(ERRORS):
                s.geometry(b,True)
        bad = deepcopy(self.a)
        bad[0]["layout"][0][-1] = (SECRET,1,7167,0)
        with self.assertRaises(ERRORS):
            s.geometry(bad,False)


if __name__=="__main__":
    unittest.main()
