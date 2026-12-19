"""CPU-only window logic, no actual prompts or devices."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import test_observe
import window21 as win


def synthetic():
    frames,cases,shapes=test_observe.fixture(win.LENGTH)
    events,_,steps,_=win.observed.bind(frames,cases,win.LENGTH,shapes)
    arm=dict(rows=list(cases.values()),events=list(events.values()),steps=steps,
             layout=[f["rows"] for f in frames],summary=dict(sse_set_sha256="left",trace_sha256={}))
    scores=[]
    offsets=[]
    for frame in frames:
        entries=[]
        starts=[]
        for row in frame["rows"]:
            starts.append(len(entries))
            for _ in range(1+row[3]):
                entries.append(["private-a","private-b",1.])
        offsets.append(starts)
        scores.append(entries)
    a=win.prepare(arm,list(range(2,34)))
    a.update(rank=scores,offsets=offsets)
    return a


def update_rank(b,j):
    event=b["events"][2][j-1]
    subrow=b["offsets"][event.step-1][event.slot]+int(event.role=="bonus")
    b["rank"][event.step-1][subrow]=["private-c","private-a",2.]


def change_row(b,j,**changes):
    e=b["events"][2][j-1]
    path=b["path"]
    frame=path["slabs"][e.step-1-path["warmup"]]
    frame[e.slot]=frame[e.slot]._replace(**changes)


class Windows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a=synthetic()

    def arm(self,cut=9):
        b=deepcopy(self.a)
        b["summary"]["sse_set_sha256"]="right"
        if cut is not None:
            b["rows"][2]["ids"][cut-1]=13
        return b

    def request(self,b):
        return win.compare_request(self.a,b,2,2)

    def test_bonus_once_cut_inclusive_before_output(self):
        b=self.arm()
        update_rank(b,7)
        r=self.request(b)
        self.assertEqual(r["ending_forwards"],dict(local=4,strong=4))
        self.assertEqual(r["window_start"],dict(local=2,strong=2))
        self.assertEqual(r["positions"]["local"][1],8)
        self.assertEqual(r["forward_pairs"]["local"][1],4)
        self.assertEqual(r["positions"]["strong"][4],2)
        self.assertEqual(r["first_rank_change"]["all"]["any"],7)
        self.assertEqual(r["first_rank_change"]["strong"]["unique_winner"],7)
        # Rejection and acceptance are outputs. Do not select only matching decisions.
        b=self.arm(8)
        e=b["events"][2][7]
        b["events"][2][7]=e._replace(role="rejected",accepted=False)
        self.assertEqual(self.request(b)["ending_forwards"]["strong"],4)

    def test_same_local_different_full_shape_and_members(self):
        b=self.arm()
        # The first draft shares a step with the next request's first chunk.
        change_row(b,2,members=(2,27))
        update_rank(b,2)
        r=self.request(b)
        self.assertEqual(r["ending_forwards"],dict(local=4,strong=3))
        self.assertEqual(r["window_start"]["strong"],4)
        self.assertEqual(r["first_rank_change"]["local"]["any"],2)
        self.assertEqual(r["first_rank_change"]["strong"],{})
        b=self.arm()
        change_row(b,2,shapes=((32768,2,1),(17024,7168,0)))
        self.assertEqual(self.request(b)["ending_forwards"],dict(local=4,strong=3))
        change_row(b,2,shapes=((32768,2,1),(17024,7167,0)))
        self.assertEqual(self.request(b)["ending_forwards"],dict(local=3,strong=3))

    def test_previous_draft_matters_gaps_restart_and_postcut_ignored(self):
        b=self.arm()
        b["events"][2][7]=b["events"][2][7]._replace(draft="other")
        update_rank(b,10)
        r=self.request(b)
        self.assertEqual(r["ending_forwards"],dict(local=0,strong=0))
        self.assertEqual(r["first_rank_change"]["all"],{})
        self.assertEqual(win.advance(8,(2,6),(3,8),True),1)
        self.assertEqual(win.advance(8,(2,6),(3,7),True),9)
        self.assertEqual(win.advance(8,(2,6),(2,6),True),8)
        self.assertEqual(win.advance(8,(2,6),(3,7),False),0)

    def test_tied_rank_and_no_winner_claim(self):
        self.assertEqual(win.rank_change(("a","b",0),("b","a",0)),set())
        self.assertEqual(win.rank_change(("a","b",1),("b","a",1)),{"any","unique_winner"})
        self.assertEqual(win.rank_change(("a","b",0),("b","a",1)),{"any","margin"})
        with self.assertRaises(ValueError):
            win.rank_change(("a","a",1),("b","a",1))

    def test_denominators_privacy_and_unranked(self):
        b=self.arm()
        update_rank(b,9)
        out=win.compare(self.a,b,list(range(2,34)),True)
        self.assertEqual(out["decode_positions_through_cut"],31*511+8)
        self.assertEqual(out["measured_exact"],31)
        self.assertEqual(out["local"]["by_forward_count"]["4"]["first_mismatches_in_window"],1)
        self.assertEqual(out["strong"]["by_forward_count"]["16"]["first_mismatches_in_window"],0)
        self.assertEqual(out["raw_top2"]["strong"]["first_changes"]["any"]["at"],1)
        self.assertNotIn("private-",json.dumps(out,sort_keys=True))
        b=self.arm(1)
        b.pop("rank")
        out=win.compare(self.a,b,list(range(2,34)),False)
        self.assertFalse(out["rank_available"])
        self.assertEqual(out["prefill_first_mismatches"],1)
        self.assertEqual(out["decode_first_mismatches"],0)
        with self.assertRaises(ValueError):
            win.compare(self.a,self.a,list(range(2,34)))

    def test_trace_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/"sample-0.jsonl"
            file.write_bytes(b"{}\n")
            arm=self.arm()
            arm["summary"]["trace_sha256"][file.name]="wrong"
            with self.assertRaisesRegex(ValueError,"raw trace drift"):
                win.prepare(arm,list(range(2,34)),file)

    def test_raw_failure_preserved_and_pin_mandatory_when_provided(self):
        report=dict(raw_sampler_coverage_passed=False,scores=dict(pre_sample_token_rank={"other":2}))
        with patch.object(win.free21,"audit",return_value=report),patch.object(
                win.sched21,"bind_shadow",return_value=self.a):
            _,status=win.recheck(None,None,None,"free",None)
            self.assertEqual(status["original_audit_rc"],2)
            self.assertFalse(status["original_raw_pass"])
            with self.assertRaises(ValueError):
                win.recheck(None,None,None,"free","wrong")


if __name__=="__main__":
    unittest.main()
