"""Synthetic CPU controls for the four-recipient post-write recheck."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

import sample127 as s


def h(x):
    return s.sha(str(x).encode())


def initial():
    key=h("request-20")
    scores=[dict(flat=0,hidden=dict(dtype="torch.bfloat16",width=5120,sha256=h("hidden")),
                 logits=dict(dtype="torch.float32",width=800,sha256=h("logits")),
                 fp32=h("logits"),top=[[h("high"),10],[h("low"),9]])]
    point=dict(slot=0,prompt=key,previous=0,input_start=16128,q=16640,end=s.Q,
               prefix=s.tokens([]),input_last=s.tokens([17]),draft=None,scores=scores)
    frame=dict(rows=[[key,16128,16640,0]],results=[[1,None,h(0),h(0),None]],trace26=point,
               witness26=None,step=1)
    ev=s.Event(1,0,0,1,16640,False,"prefill",None,None,16128,16640)
    return frame,key,ev


class Sample(unittest.TestCase):
    def test_pins_and_fixed_target(self):
        self.assertTrue(all(s.base.pin(x[1]) for x in s.SEALED.values()))
        self.assertTrue(s.base.pin(s.AUDIT))
        with self.assertRaises(ValueError):
            s.review(Path("relative"),s.AUDIT)

    def test_focus_fields(self):
        frame,key,ev=initial()
        row,=s.focus_rows(frame,[7],key,17,0,[ev])
        self.assertEqual(row.logits,row.fp32)
        other=[row]*494+[row._replace(hidden=h("new"),logits=h("other"))]*18
        result=s.sampled([row]*512,other)
        self.assertEqual(result["hidden"],dict(first=495,last=512,count=18))
        self.assertEqual(result["logits"],result["hidden"])
        self.assertIsNone(result["top"]["first"])
        self.assertEqual(result["choice"]["count"],0)
        self.assertNotRegex(json.dumps(result),r"[a-f0-9]{64}")

    def test_reject_foreign_prefix_or_top(self):
        for fault in ("prefix","flat","witness","top","input","draft","nonfinite"):
            frame,key,ev=initial()
            point=frame["trace26"]
            raw=point["scores"][0]
            if fault=="prefix":
                point["prefix"]=h("wrong")
            if fault=="flat":
                raw["flat"]=1
            if fault=="witness":
                frame["witness26"]=dict(raw={"sha256":h("another")},index=0)
            if fault=="top":
                raw["top"].reverse()
            if fault=="input":
                point["input_last"]=h("wrong")
            if fault=="draft":
                point["draft"]=h(7)
            if fault=="nonfinite":
                raw["top"][0][1]=float("inf")
            with self.subTest(fault=fault),self.assertRaises(ValueError):
                s.focus_rows(frame,[7],key,17,0,[ev])

    def test_accepted_bonus(self):
        frame,key,ev=initial()
        p=frame["trace26"]
        frame.update(rows=[[key,s.Q,2,1]],results=[[2,True,h(6),h(7),h(6)]],step=2)
        p.update(previous=1,end=s.Q+1,q=2,input_start=s.Q,prefix=s.tokens([4]),
                 input_last=s.tokens([4]),draft=h(6))
        p["scores"].append(dict(p["scores"][0],flat=1))
        first=ev._replace(step=2,role="accepted",start=s.Q,length=2)
        records=s.focus_rows(frame,[4,6,7],key,17,1,[first,first._replace(role="bonus")])
        self.assertEqual([x.choice for x in records],[s.tokens([6]),s.tokens([7])])
        self.assertEqual([x.role for x in records],["accepted","bonus"])

    def test_all_events(self):
        _,_,ev=initial()
        names=[f"request-{i:02}" for i in range(32)]
        a=dict(ids={k:list(range(512)) for k in names},events={k:[ev]*512 for k in names})
        b=deepcopy(a)
        b["ids"][names[4]][505]+=1
        b["events"][names[1]][504]=ev._replace(accepted=True,slot=1)
        result=s.emitted(a,b,False)
        self.assertEqual(result["positions"],16384)
        self.assertEqual(result["matched_tokens"],16383)
        self.assertEqual(result["exact_requests"],31)
        self.assertEqual(sum(result["event_field_differences"].values()),2)
        self.assertEqual(len(result["event_field_differences"]),11)

    def test_full_rank_field_accounting(self):
        point=s.Point("layout","a",(h("state"),)*128,"FULL")
        a=[[point]*849 for _ in range(4)]
        b=[[point._replace(mapping="b")]*849 for _ in range(4)]
        for rank,layer,offset in ((0,16,1),(3,16,0),(2,35,0)):
            values=list(point.states)
            values[2*layer+offset]=h("changed")
            b[rank][821]=point._replace(states=tuple(values),mapping="b")
        result=s.state(a,b)
        self.assertEqual(result["checked"],434688)
        self.assertEqual(result["changed"],3)
        self.assertEqual(result["first"],dict(step=822,layer=16,mode="FULL",
                                              fields=dict(ssm=[3],conv=[0])))
        self.assertEqual(result["changed_by_field"],dict(conv=1,ssm=1,k=1,v=0))
        self.assertEqual(result["different_physical_mapping_rank_steps"],3396)
        b[0][821]=point._replace(logical="other")
        with self.assertRaisesRegex(ValueError,"logical state"):
            s.state(a,b)

    def test_cache_bytes(self):
        frame=[[h("A"),s.Q,2,1],[h("B"),s.Q+2,2,1]]
        digest=s.sha(json.dumps([r[:3] for r in frame],separators=(",",":")).encode())
        counts=dict(ssm=4,conv=8,k=4,v=4)
        states=[[l,k,s.row.SIZE[k]*counts[k],h((l,k))] for l,k in s.row.LAYERS]
        raw=dict(step=805,layout=digest,sequence=[[[1,2],2],[[3,4],1]],mode="FULL",replay=1,
                 channels=2560,page=128,slots=h("slots"),states=states,
                 active_bytes=sum(x[2] for x in states),
                 metadata_groups=[int(i%4==3) for i in range(64)])
        self.assertEqual(len(s.point(raw,805,frame).states),128)
        states[0][2]+=4
        with self.assertRaisesRegex(ValueError,"cache ABI"):
            s.point(raw,805,frame)


if __name__=="__main__":
    unittest.main()
