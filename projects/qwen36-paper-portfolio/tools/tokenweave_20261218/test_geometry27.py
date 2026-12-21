"""Synthetic CPU controls for prefill coverage, row maps, and hidden/logit alignment."""
from copy import deepcopy
import json
import unittest

import geometry27 as g
import test_observe as old


def make():
    frames,cases,shapes=old.fixture(g.Q)
    events,hits,steps,summary=g.OBS.bind(frames,cases,g.Q,shapes)
    arm=dict(events=list(events.values()),layout=[f["rows"] for f in frames],rows=list(cases.values()),
             steps=steps,pid=11,release=100,summary=dict(summary,sse_set_sha256="one"))
    records=[]
    for i,e in enumerate(events[g.I]):
        records.append(dict(position=i+1,step=e.step,role=e.role,offset=e.offset,slot=e.slot,
                   flat=int(e.role=="bonus"),hidden="hidden_private",logits="logits_private",
                   choice="token_private",draft=e.draft,top=[["token_private",5.],["other",4.]],gap=1.))
    return arm,records


class Geometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arm,cls.records=make()

    def test_receipt_and_output(self):
        points=g.geometry(self.arm,self.records,g.I)
        self.assertEqual(points["first_seen_measured_1based"],21)
        self.assertEqual(points["cached"],16128)
        self.assertEqual([x["q"] for x in points["blocks"]],[7168,7168,2304])
        first=points["first_output"]
        self.assertEqual(first["absolute_input_position"],32767)
        self.assertEqual(first["compressed_score_row"],0)
        self.assertEqual(first["physical_query_row"],2303)
        self.assertEqual(points["output_280"]["role"],"accepted")
        self.assertEqual(g.at(self.arm,self.records,281)["physical_query_row"],1)
        self.assertEqual(g.at(self.arm,self.records,281)["compressed_score_row"],1)

    def test_mixed_first_output(self):
        arm,records=deepcopy((self.arm,self.records))
        e=arm["events"][g.I][0]
        frame=arm["layout"][e.step-1]
        frame.insert(0,[g.I-1,32778,2,1])
        arm["events"][g.I][0]=e._replace(offset=2,slot=1,width=2,rows=e.rows+2)
        records[0].update(offset=2,slot=1,flat=2)
        points=g.geometry(arm,records,g.I)
        self.assertEqual(points["first_output"]["compressed_score_row"],2)
        self.assertEqual(points["first_output"]["physical_query_row"],2305)
        records[0]["flat"]=2305
        with self.assertRaisesRegex(ValueError,"sample row"):
            g.geometry(arm,records,g.I)

    def test_physical_divergence_and_block_boundaries(self):
        x=g.blocks(self.arm,g.I)["blocks"]
        y=deepcopy(x)
        y[0]["q"]-=128
        y[0]["end"]-=128
        y[0]["total"]-=128
        y[1]["start"]-=128
        y[1]["q"]+=128
        y[1]["total"]+=128
        stat=g.intervals(x,y)
        self.assertEqual(stat["first_different_block"]["first_cut"],23168)
        self.assertEqual(stat["first_different_physical_row"]["rows_at_start"],[7040,0])
        self.assertEqual(stat["first_different_input_geometry"]["logical_span"],[16128,23168])

    def test_receipt_guards(self):
        for name in ("cache","start","width","event"):
            arm=deepcopy(self.arm)
            if name=="cache":
                arm["rows"][g.I]["cached"]=0
            elif name=="event":
                e=arm["events"][g.I][0]
                arm["events"][g.I][0]=e._replace(offset=4)
            else:
                r=next(z for f in arm["layout"] for z in f if z[0]==g.I)
                r[1 if name=="start" else 2]+=1
            with self.assertRaises(ValueError):
                g.geometry(arm,self.records,g.I)

    def test_split_and_redaction(self):
        other,rows=deepcopy((self.arm,self.records))
        other.update(pid=12,release=200)
        other["summary"]["sse_set_sha256"]="two"
        other["rows"][g.I]["ids"][279]=8
        rows[0]["hidden"]="different"
        rows[279].update(choice="other",top=[["other",5.],["token_private",4.]])
        rows[280]["draft"]="later"
        x=g.geometry(self.arm,self.records,g.I)
        y=g.geometry(other,rows,g.I)
        result=g.compare((self.arm,self.records),(other,rows),x,y)
        self.assertEqual(result["first_observed"]["hidden"],1)
        self.assertIsNone(result["first_observed"]["draft"])
        self.assertTrue(result["output_280"]["opposite_choices"])
        self.assertFalse(result["causal_attribution"])
        self.assertNotIn("private",json.dumps([x,y,result]))


if __name__=="__main__":
    unittest.main()
