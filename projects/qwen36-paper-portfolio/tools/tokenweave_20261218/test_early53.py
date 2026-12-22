"""On CPU only. Exercise the S27 sampler binder and actual S52 geometry predicate."""
import json
from pathlib import Path
import unittest

import early53 as e
import geometry27 as g
import lse52 as extension
import q32native27 as q

KEYS = ["private-prompt-"+str(i) for i in range(34)]
Q=e.Q


def sample(candidate):
    cases={key:dict(cached=16128 if i else 0, ids=[123456789]*512, widths=[1]*512)
           for i,key in enumerate(KEYS)}
    if candidate:
        for i,j in ((2,2),(3,3),(4,5),(22,2)):
            cases[KEYS[i]]["ids"][j-1] += 1
    frames=[]
    def add(rows, drafts=None, pos=1):
        results=[]
        for key,start,size,flag in rows:
            token = q.OBS.token_hash([cases[key]["ids"][pos-1]])
            results.append([1,False if flag else None,token,token,drafts if flag else None])
        frames.append(dict(rows=rows,results=results))
    def pre(i):
        start=cases[KEYS[i]]["cached"]
        while start<Q:
            width = min(Q-start,6400 if candidate and i==22 else 7168)
            add([[KEYS[i],start,width,0]])
            start += width
    for i in range(2):
        pre(i)
        for j in range(2,513):
            add([[KEYS[i],Q+j-2,1,0]],pos=j)
    first=len(frames)
    for i in range(2,34):
        pre(i)
    for j in range(2,513):
        if j==3:
            add([[KEYS[i],Q+j-2,2,1] for i in range(2,14)]+[[KEYS[14],Q+j-2,1,0]],
                ("a" if candidate else "b")*64,j)
            add([[KEYS[i],Q+j-2,1,0] for i in range(15,34)],pos=j)
        else:
            add([[KEYS[i],Q+j-2,1,0] for i in range(2,34)],pos=j)
    # Move the first decode of two completed prompts into the next prefill.
    pre_next=first+6
    decode=next(f for f in frames[pre_next:] if len(f["rows"])==32)
    for _ in range(2):
        frames[pre_next]["rows"].append(decode["rows"].pop(0))
        frames[pre_next]["results"].append(decode["results"].pop(0))
    layout=[f["rows"] for f in frames]
    engine=[q.OBS.geometry(x,Q) for x in layout]
    events,_,steps,_=q.OBS.bind(frames,cases,Q,engine)
    arm=dict(rows=list(cases.values()),events=list(events.values()),steps=steps,layout=layout)
    trace=[]
    ids=arm["rows"][22]["ids"]
    for i,event in enumerate(arm["events"][22]):
        point=dict(position=i+1,step=event.step,role=event.role,slot=event.slot,offset=event.offset,
                   flat=event.slot,hidden="secret-hidden",logits="secret-logits",top="sensitive-top",
                   choice=str(ids[i]),dtype="bf16",width=256,draft=None,prefix="secret-prefix")
        if candidate and i==0:
            point.update(hidden="private-h",logits="private-l",top="private-t")
        trace.append(point)
    return arm,trace


class Check(unittest.TestCase):
    def test_s27_and_s52(self):
        pair=[sample(x) for x in (False,True)]
        arms,trace=zip(*pair)
        output=e.summarize(q,g,extension,arms,trace,KEYS)
        self.assertEqual(output["measured_exact"],28)
        self.assertEqual(output["warmup_exact"],2)
        self.assertEqual(len(output["possible_B_steps"]),1)
        self.assertEqual(output["earliest_B_step"],arms[1]["events"][3][2].step)
        counts=output["counts"]
        self.assertEqual((counts["output"]["before"],counts["output"]["at_first"],
                          counts["output"]["later"]),(2,1,1))
        self.assertEqual(counts["proposed_id"]["requests_with_difference"],12)
        self.assertEqual(counts["proposed_id"]["same_prior_ids"],11)
        self.assertEqual(counts["hidden"]["first_output_position"],1)
        self.assertEqual(counts["hidden"]["before"],1)
        self.assertEqual(output["prefill_changes"]["first_different_block"],1)
        first=output["requests"][20]["hidden"]
        self.assertEqual(first["B"]["role"],"prefill")
        self.assertEqual(first["B"]["query_row"],3839)
        self.assertFalse(output["formal"] or output["causal_attribution"] or
                         output["performance_credit"] or output["numerical_gate_passed"])
        encoded=json.dumps(output,allow_nan=False)
        for secret in ("secret-","private-","123456789","sensitive-","a"*64,"b"*64):
            self.assertNotIn(secret,encoded)

    def test_no_eligible_or_boundary_frame(self):
        frame=[[str(i),Q+1,2,1] for i in range(12)]+[["tail",Q+510,1,0]]
        self.assertEqual(e.eligible_steps([frame],extension.audit_frame),[1])
        frame[-1][1]+=1
        self.assertEqual(e.eligible_steps([frame],extension.audit_frame),[])
        self.assertEqual(e.relation(11,[]),"no_eligible_frame")
        self.assertEqual(e.relation(10,[10,20]),"at_first")
        self.assertEqual(e.relation(20,[10,20]),"later")

    def test_bonus_and_missing_draft(self):
        event=q.OBS.Event(9,0,0,1,2,False,"bonus",None,None,Q,2)
        data=[[]]*8+[[["hidden-key",Q,2,1]]]
        info=e.locate(event,3,data,"hidden-key")
        self.assertEqual((info["query_row"],info["score_row"]),(1,1))
        with self.assertRaises(ValueError):
            e.locate(event,2,data,"hidden-key")
        with self.assertRaises(ValueError):
            e.locate(event,3,data,"wrong-key")
        a,b=[sample(x)[0] for x in (False,True)]
        b["events"][3][2]=b["events"][3][2]._replace(draft=None)
        result=e.request(3,(a,b),KEYS[3],[4])
        self.assertFalse(result["draft"]["both_have_draft"])
        self.assertIsNone(result["proposed_id"])

    def test_invalid_coverage(self):
        a,b=[sample(x) for x in (False,True)]
        b[1][0]["step"]+=1
        with self.assertRaisesRegex(ValueError,"focus event drift"):
            e.request(22,(a[0],b[0]),KEYS[22],[1],(a[1],b[1]))
        b[0]["events"][4].pop()
        with self.assertRaisesRegex(ValueError,"incomplete"):
            e.request(4,(a[0],b[0]),KEYS[4],[1])

    def test_readers_and_pinning(self):
        for name,pin in e.READERS.items():
            raw=Path(__file__).with_name(name).read_bytes().replace(b"\r\n",b"\n")
            self.assertEqual(e.sha256(raw).hexdigest(),pin)
        with self.assertRaises(ValueError):
            e.pinned(Path(__file__),"0"*64)


if __name__ == "__main__":
    unittest.main()
