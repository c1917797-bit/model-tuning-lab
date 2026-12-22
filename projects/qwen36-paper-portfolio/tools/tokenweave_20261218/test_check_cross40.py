"""Synthetic consistency and evidence tests. No NPU, model, or target access."""
from copy import deepcopy
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import check_cross40 as c


def fixture(gate=False,boundary=False):
    a = [i*7168 for i in range(10)]+[65408]
    r = [0]+[4480+i*7168 for i in range(9)]+[65408]
    cuts = {"A":a+[65536],"R":r+[65536]}
    delta = {k:dict(first=None,rows=0) for k in c.cross.base.FIELDS}
    native = dict(delta=delta,final_conv_equal=True,final_fla_equal=not gate,rows=65536,
                  postgate_and_local_anchor_pairs=12)
    if gate:
        delta["g"] = dict(first=9,rows=1)
    if gate or boundary:
        delta["fla"] = dict(first=10 if gate else 17,rows=2*gate+boundary)
    pairs = {}
    for left,right in combinations(c.ARMS,2):
        x = gate and left[0]!=right[0]
        y = boundary and left[1]!=right[1]
        points = sorted(set(cuts[left[1]]) & set(cuts[right[1]]))
        pairs[left+"_"+right] = dict(rows=2*x+y,words=3*x+y,first=10 if x else 17 if y else None,
                                    states=[[p,8 if x and p else 0] for p in points])
    prior = dict(starts=[a,r],stack=["0.30.0+empty","0.30.0"],torch_npu="2.10.0.post7")
    doc = dict(prior,key="request-23",prompt=65536,layer=0,rank=0,physical=2,source=c.SOURCE,
               native_receipt=c.cross.NATIVE,owners=dict(zip("AR",c.cross.base.OWNERS)),
               arms=list(c.ARMS),order="native gates / native FLA cuts",
               blocks=dict.fromkeys(c.ARMS,11),live_anchor_pairs=dict(A=0,R=12),
               no_collectives=True,unobserved_height_assumes_no_padding=True,
               formal=False,TP4=False,full_state=False,performance_claim=False,
               numerical_approval=False,plan_only=False,diagonal_bitwise_controls=True,
               native=deepcopy(native),pairs=pairs)
    return doc,prior,dict(native,matched=12)


class Relations(unittest.TestCase):
    def test_equal_gate_boundary_and_both(self):
        for gate in (False,True):
            for boundary in (False,True):
                result = c.validate(*fixture(gate,boundary))
                self.assertEqual(len(result),6)
                self.assertEqual(result["AA_AR"]["rows"],int(boundary))
                self.assertEqual(result["AA_RA"]["rows"],2*gate)
                self.assertEqual(result["AA_RR"]["ends"],2)
                self.assertEqual(result["AR_RR"]["ends"],11)
                self.assertEqual(result["AA_RR"]["final_words"],8*gate)

    def test_impossible_first_and_distances(self):
        for key,value,error in (("first",8,"first"),("words",12,"Hamming"),
                                ("rows",3,"Hamming"),("first",65535,"row"),
                                ("words",1,"word"),("rows",True,"row")):
            doc,p,n = fixture(True)
            doc["pairs"]["AA_RA"][key] = value
            with self.assertRaisesRegex(ValueError,error):
                c.validate(doc,p,n)
        doc,p,n = fixture(True)
        doc["pairs"]["AA_RA"]["states"][-2][1] += 1
        with self.assertRaisesRegex(ValueError,"Hamming"):
            c.validate(doc,p,n)

    def test_controls_cuts_and_coverage(self):
        for mutation,error in (
            (lambda d:d["pairs"].pop("AR_RA"),"six pairs"),
            (lambda d:d["pairs"]["AA_RR"].update(first=15),"diagonal"),
            (lambda d:d["pairs"]["AA_RR"]["states"].insert(1,[4480,0]),"cuts"),
            (lambda d:d["pairs"]["RA_RR"]["states"][0].__setitem__(1,1),"initial"),
            (lambda d:d["pairs"]["AR_RR"]["states"].pop(),"cuts"),
            (lambda d:d["native"]["delta"]["q"].update(rows=1,first=5),"upstream"),
            (lambda d:d.update(source="a"*64),"source"),
            (lambda d:d.update(diagonal_bitwise_controls=False),"control"),
            (lambda d:d.update(numerical_approval=True),"scope"),
        ):
            doc,p,n = fixture(True)
            mutation(doc)
            with self.assertRaisesRegex(ValueError,error):
                c.validate(doc,p,n)


class Evidence(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.a = self.root/".main-state"/c.ADMISSION
        self.owner = self.root/c.OWNER
        self.a.mkdir(parents=True)
        self.owner.mkdir()
        (self.a.parent/("single-"+c.TAG+".denied")).mkdir()
        self.admit = dict(boot_id=c.BOOT,mode="single",budget=142,card=2,at_boottime=12.,
                          latest_planned_end=274.,backfill_for=None)
        (self.a/"admission.json").write_text(json.dumps(self.admit))
        (self.a/"native_exit.json").write_text(json.dumps(dict(status=0,target_boottime=42.)))
        (self.owner/"physical-mapping.json").write_text(json.dumps(
            dict(logical=0,visible_count=1,physical=2)))
        (self.owner/"exit_code").write_text("0")
        self.path = self.owner/"cross.json"
        self.path.write_bytes(b"log line\n"+json.dumps(fixture()[0]).encode()+b"\n")
        result = c.digest(self.path)
        self.line = (result+"  "+str(self.path)+"\n").encode()
        self.manifest = self.owner/"SHA256SUMS"
        self.manifest.write_bytes(self.line)
        ctx = patch.multiple(c,RESULT=result,MANIFEST=sha256(self.line).hexdigest())
        ctx.start()
        self.addCleanup(ctx.stop)

    def test_receipt_identity_and_absolute_path(self):
        doc,receipt = c.receipts(self.root)
        self.assertEqual(doc,fixture()[0])
        self.assertEqual(receipt["admission"],c.ADMISSION)
        self.path.write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError,"entry drift"):
            c.receipts(self.root)

    def test_forged_receipt_and_duplicate_admission(self):
        for key,value in (("boot_id","wrong"),("budget",100),("card",3),("latest_planned_end",10.)):
            (self.a/"admission.json").write_text(json.dumps(dict(self.admit,**{key:value})))
            with self.assertRaisesRegex(ValueError,"clock"):
                c.receipts(self.root)
        other = self.a.parent/("single-"+c.TAG+".extra")
        other.mkdir()
        (other/"admission.json").write_text(json.dumps(self.admit))
        with self.assertRaisesRegex(ValueError,"ambiguous"):
            c.receipts(self.root)

    def test_reject_duplicate_and_unlisted_result(self):
        for data,error in ((self.line*2,"entry drift"),
                           ((c.digest(self.owner/"exit_code")+"  ./exit_code\n").encode(),"missing")):
            self.manifest.write_bytes(data)
            with patch.object(c,"MANIFEST",sha256(data).hexdigest()):
                with self.assertRaisesRegex(ValueError,error):
                    c.receipts(self.root)


if __name__=="__main__":
    unittest.main()
