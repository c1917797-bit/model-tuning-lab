"""CPU-only trace edge cases. No timing, model or device assertions."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import sched21 as sched
from test_observe import fixture


def traces(swap=False):
    frames,cases,shapes=fixture(sched.LENGTH)
    if swap:
        # Keep every ordinal and shape, exchange only two request identities.
        for frame in frames:
            for row in frame["rows"]:
                row[0]={2:3,3:2}.get(row[0],row[0])
    events,_,steps,counts=sched.observed.bind(frames,cases,sched.LENGTH,shapes)
    counts.update(owner="a",sse_set_sha256="a",trace_sha256={})
    return dict(rows=list(cases.values()),events=list(events.values()),steps=steps,
                layout=[f["rows"] for f in frames],summary=counts)


class Service(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a=traces()
        cls.keys=list(range(2,34))

    def arm(self):
        b=deepcopy(self.a)
        b["summary"].update(owner="b",sse_set_sha256="b")
        return b

    def test_identity_change_without_ordinal_drift(self):
        b=traces(True)
        b["summary"].update(owner="b",sse_set_sha256="b")
        doc=sched.analyze(self.a,b,self.keys,True)
        self.assertEqual(doc["first_worker_layout"],1)
        self.assertIsNone(doc["first_worker_shape"])
        self.assertIsNone(doc["engine"]["first_geometry"])
        self.assertEqual(doc["measured_exact"],32)
        self.assertEqual(doc["prefill"]["same_prompt_at_ordinal"],30)
        self.assertEqual(doc["prefill"]["same_local_shape_by_prompt"],30)
        self.assertEqual(doc["prefill"]["same_local_shape_by_ordinal"],32)
        first=doc["requests"]["request-00"]["first_schedule_changes"]
        self.assertEqual(first["local"],["input",16128])
        self.assertEqual(first["at_local"][0][4],0)
        self.assertEqual(first["at_local"][1][4],2)
        self.assertNotIn("draft",first)

    def test_stop_at_mismatch_before_later_draft(self):
        b=self.arm()
        b["rows"][2]["ids"][1]=8
        events=b["events"][2]
        events[1]=events[1]._replace(accepted=False,role="rejected")
        events[3]=events[3]._replace(draft="different")
        result=sched.analyze(self.a,b,self.keys,True)
        self.assertEqual(result["measured_exact"],31)
        first=result["requests"]["request-00"]
        self.assertEqual(first["first_mismatch"],2)
        self.assertEqual(first["first_schedule_changes"],{})
        events[1]=events[1]._replace(draft="different")
        result=sched.analyze(self.a,b,self.keys,True)
        self.assertEqual(result["requests"]["request-00"]["first_schedule_changes"],
                         {"draft":["output",2]})
        self.assertEqual(result["first_change_by_outcome"]["diverged"]["draft"],{"at_first_mismatch":1})

    def test_block_intersection(self):
        row=lambda s,n:SimpleNamespace(start=s,q=n)
        x=[row(4,6),row(10,4)]
        y=[row(4,3),row(7,6),row(13,1)]
        cuts=[(lo,hi) for lo,hi,_,_ in sched.overlap(x,y,14)]
        self.assertEqual(cuts,[(4,7),(7,10),(10,13),(13,14)])
        with self.assertRaises(ValueError):
            list(sched.overlap(x,[row(5,9)],14))

    def test_decode_bonus_and_score_alignment(self):
        path=sched.paths(self.a,self.keys,sched.LENGTH)
        accepted,bonus=self.a["events"][2][1:3]
        left=sched.dispatch(path,2,accepted,sched.LENGTH)
        right=sched.dispatch(path,2,bonus,sched.LENGTH)
        self.assertIs(left[0],right[0])
        self.assertEqual((left[1],right[1]),(0,1))
        with self.assertRaises(ValueError):
            sched.dispatch(path,3,bonus,sched.LENGTH)
        with self.assertRaises(ValueError):
            sched.dispatch(path,2,bonus._replace(offset=100),sched.LENGTH)

    def test_only_same_n_real_mixed_rows_are_zone_comparable(self):
        x=sched.Row(1,16128,7198,0,0,(1,7198,1,2),("x","y"),
                    ((16128,7198,0),(32768,2,1)),0)
        y=x._replace(offset=2)
        self.assertEqual(sched.zone_cut(x,y,16128,16800),16128+598)
        self.assertIsNone(sched.zone_cut(x,y._replace(geometry=(1,7196,1,2)),16128,16800))
        self.assertIsNone(sched.zone_cut(x,x,16128,16800))

    def test_native_iteration_tail_and_rejection(self):
        x=dict(steps=[(1,4,0,0)])
        y=dict(steps=[(1,4,0,0),(0,0,1,2)])
        result=sched.engine_pair(x,y)
        self.assertEqual(result["first_geometry"],2)
        self.assertEqual(result["at_first_geometry"],[None,[0,0,1,2]])
        with self.assertRaises(ValueError):
            sched.analyze(self.a,self.a,self.keys)
        b=self.arm()
        b["steps"][0]=(0,0,1,2)
        with self.assertRaises(ValueError):
            sched.analyze(self.a,b,self.keys)


if __name__=="__main__":
    unittest.main()
