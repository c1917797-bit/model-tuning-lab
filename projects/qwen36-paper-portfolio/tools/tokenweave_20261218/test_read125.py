"""S125 negative controls. Pure Python, no host files or accelerators."""
from copy import deepcopy
from hashlib import sha256
import json
import unittest

import read125 as r


def h(x):
    return sha256(str(x).encode()).hexdigest()


def fixture(step,n=2):
    rows=[[h(i),33100,2,1] for i in range(n)]
    seq=[[[2*i+1,2*i+2],2] for i in range(n)]
    ids=[int(i%4==3) for i in range(64)]
    groups=[seq,list(range(2*n))]
    states=[[i,k,2*n*r.CELL,h((i,k))] for i,k in r.FIELDS]
    header=dict(rank=0,logical=0,physical=2,candidate=False,pid=123,length=r.Q,source=h("src"))
    core=dict(step=step,mode="FULL",replay=1,layout=h(step),states=states)
    cache=dict(core,metadata_groups=ids,sequence=seq,active_bytes=1,channels=2560,page=128,
               slots=h(json.dumps(groups)))
    doc=dict(core,**header,schema=64,groups=groups,
             rows=[[h((i,x)) for x in range(2*n)] for i in range(128)])
    frame=dict(rows=rows,results=[[2,True,h("a"),h("ab"),h("a")] for _ in range(n)])
    return dict(cache=cache,rows=doc,frame=frame,prefix="same"),header


def sample():
    frame,_=fixture(812)
    nxt,_=fixture(813)
    for row in nxt["frame"]["rows"]:
        row[1]+=2
    runs={name:{812:deepcopy(frame),813:deepcopy(nxt)} for name in r.ARMS}
    for name in ("A60","B109","B123"):
        for t in (812,813):
            runs[name][t]["rows"]=None
    runs["A60"][812]["cache"]["states"][96][3]=h("A60-only")
    return runs


class Receipts(unittest.TestCase):
    def setUp(self):
        self.names={h(i):f"request-{i:02}" for i in range(2)}
        self.runs=sample()

    def compare(self):
        return r.compare(self.runs,self.names,812,48,2)

    def test_pins_inventory(self):
        self.assertEqual(len(r.ARMS),8)
        self.assertEqual([k for k,v in r.ARMS.items() if v[-1]],list(r.ROW_ARMS))
        for _,_,seal,cache,row in r.ARMS.values():
            self.assertTrue(r.pin(cache) and (not seal or r.pin(seal)) and (not row or r.pin(row)))
        line=(h("x")+"  ./Bobs/file\n").encode()
        self.assertEqual(r.inventory(line),{"Bobs/file":h("x")})
        with self.assertRaises(ValueError):
            r.inventory(line+line)

    def test_missing_is_not_no_diff(self):
        result=self.compare()
        self.assertTrue(result["A60_unmatched"])
        self.assertEqual(result["matching_row_sources"]["B109"],list(r.ROW_ARMS))
        self.assertIsNone(result["A60_vs_B_changed_row_indices"]["B123"])
        self.assertEqual(result["witness_differences"],[])

    def test_off_layer_draft_cannot_explain_target(self):
        b=self.runs["B69"][812]
        b["cache"]["states"][106][3]=h("other L53")
        b["rows"]["rows"][106][3]=h("other row")
        result=self.compare()
        self.assertTrue(result["A60_unmatched"])
        hit,=result["witness_differences"]
        self.assertEqual((hit["layer"],hit["request"],hit["role"]),(53,"request-01","draft"))
        self.assertFalse(hit["target_layer"])
        self.assertTrue(hit["next_metadata"]["B69"]["expected"])
        self.assertTrue(hit["next_metadata"]["B69"]["slot_match"])

    def test_exact_witness_with_rejected_draft(self):
        a=self.runs["A69"][812]
        a["cache"]["states"][96][3]=h("A60-only")
        a["rows"]["rows"][96][1]=h("changed")
        a["frame"]["results"][0][:2]=[1,False]
        a["prefix"]="different"
        nxt=self.runs["A69"][813]
        nxt["frame"]["rows"][0][1]-=1
        nxt["cache"]["sequence"][0][1]=1
        result=self.compare()
        self.assertFalse(result["A60_unmatched"])
        self.assertEqual(result["A60_vs_B_changed_row_indices"]["B109"],[1])
        self.assertEqual(result["matching_row_sources"]["A60"],["A69"])
        self.assertFalse(result["event_prefix_matches_A60"]["A69"])
        event=result["witness_differences"][0]["next_metadata"]["A69"]
        self.assertFalse(event["expected"] or event["slot_match"])

    def test_metadata_change_or_terminal(self):
        a=self.runs["A69"][812]
        a["cache"]["states"][96][3]=h("A60-only")
        a["cache"]["sequence"][1][1]=1
        self.assertEqual(self.compare()["excluded_geometry"],["A69"])
        self.assertTrue(self.compare()["A60_unmatched"])
        self.runs["B69"][813]["frame"]["rows"].pop()
        event=r.follow(self.runs["B69"],812,48,1,1)
        self.assertFalse(event["next_present"])
        self.assertIsNone(event["expected"])

    def test_inconsistent_rows(self):
        self.runs["R72"][812]["rows"]["rows"][96][3]=h("row only")
        with self.assertRaisesRegex(ValueError,"whole/row"):
            self.compare()

    def test_binding_and_request_labels(self):
        rec,head=fixture(805,20)
        r.bind_rows(head,rec["cache"],rec["rows"])
        first=[dict(slot=i,start=33100,q=2,depth=2,request=f"request-{i:02}") for i in range(20)]
        self.assertEqual(r.label_map(first,rec)[h(13)],"request-13")
        first[13]["depth"]=1
        with self.assertRaises(ValueError):
            r.label_map(first,rec)
        rec["rows"]["groups"][1][0]=200
        with self.assertRaises(ValueError):
            r.bind_rows(head,rec["cache"],rec["rows"])


if __name__=="__main__":
    unittest.main()
