"""Independent CPU unit checks, no model, device or third-party packages."""
from hashlib import sha256
from itertools import permutations
import json
import unittest
from unittest.mock import patch

import kprobe25 as probe
import match25 as m


def document():
    base=b"\x80\x3f"*(probe.N*len(probe.WIDTHS))
    alt=base[:12]+b"\0\0"+base[14:]
    control={n:[base]*n for n in probe.HEIGHTS}
    worker={n:[base]*2688+[alt]*(n-2688) for n in probe.HEIGHTS}
    _,result=probe.synthetic([control,worker,control,control])
    return dict(synthetic=result,partition_sha256=probe.identity(result),
                owner="synthetic",pin="1"*64,receipt="2"*64,formal=False,
                hardware_order_identified=False,numerical_gate_passed=False)


def encode(doc):
    return json.dumps(doc,sort_keys=True,allow_nan=False).encode()


class Matching(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src=m.helpers(m.HERE,m.HERE)

    def test_brute_force(self):
        h0,h1,h2=(0,5120),(0,128),(1,5120)
        fixed=[(h0,0),(h0,1),(h1,0),(h2,1),(h2,1),(h2,0)]
        slots=[(h1,0),(h2,0),(h2,0),(h0,1),(h0,1),(h2,0)]
        fewest=min(sum(a!=b for a,b in zip(p,slots)) for p in permutations(fixed)
                   if all(a[0]==b[0] for a,b in zip(p,slots)))
        bound,counts=m.balance(fixed,slots)
        self.assertEqual(bound,fewest)
        self.assertEqual(sum(max(0,c["delta"]) for c in counts),fewest)
        with self.assertRaisesRegex(ValueError,"H capacities"):
            m.balance(fixed,slots[:-1]+[(h0,0)])

    def test_current_and_minimum(self):
        r=m.placement(self.src,7188,[i//128%2 for i in range(7188)])
        self.assertEqual((r["current_mismatch"],r["minimum_mismatch"]),(3654,768))
        self.assertEqual(r["verdict"],"class_count_conflict")
        rows=[i%2 for i in range(7188)]
        r=m.placement(self.src,7188,rows)
        self.assertEqual(r["current_mismatch"],2304)
        self.assertEqual(r["minimum_mismatch"],0)
        self.assertEqual(r["verdict"],"inconclusive")
        r=m.placement(self.src,7186,[1]*7186)
        self.assertEqual((r["current_mismatch"],r["minimum_mismatch"]),(0,0))
        self.assertEqual(r["verdict"],"inconclusive")
        for n in (7166,7187,8066):
            with self.assertRaisesRegex(ValueError,"geometry"):
                m.placement(self.src,n,[0]*n)

    def test_kprobe_document(self):
        doc=document()
        doc["real_comparison"]={"red_herring":42}
        raw=encode(doc)
        result=m.analyze(raw,sha256(raw).hexdigest(),self.src)
        json.dumps(result,sort_keys=True,allow_nan=False)
        self.assertEqual(result["eligible_heights"],[n for n in probe.HEIGHTS if n%2==0])
        self.assertEqual(result["excluded"],[7187])
        self.assertEqual(result["rows"],sum(probe.HEIGHTS)-7187)
        self.assertEqual(result["minimum_mismatch"],sum(x["minimum_mismatch"] for x in result["widths"]))
        self.assertFalse(result["numerical_gate_passed"])
        for r in result["widths"]:
            self.assertEqual(sum(x["native"] for x in r["inventory"]),r["n"])
            self.assertEqual(sum(x["slots"] for x in r["inventory"]),r["n"])
            self.assertEqual(sum(x["delta"] for x in r["inventory"]),0)
            if r["n"] in (7186,7188):
                self.assertEqual((r["current_mismatch"],r["minimum_mismatch"]),(2688,2688))

    def test_reject_modified(self):
        doc=document()
        with self.assertRaisesRegex(ValueError,"report SHA"):
            m.analyze(encode(doc),"x",self.src)
        doc["synthetic"]["runs"][7186][1][0]+=1
        raw=encode(doc)
        with self.assertRaisesRegex(ValueError,"partition SHA"):
            m.analyze(raw,sha256(raw).hexdigest(),self.src)
        doc["partition_sha256"]=probe.identity(doc["synthetic"])
        raw=encode(doc)
        with self.assertRaisesRegex(ValueError,"class runs"):
            m.analyze(raw,sha256(raw).hexdigest(),self.src)
        with patch.object(m.Path,"read_bytes",return_value=b"changed code"):
            with self.assertRaisesRegex(ValueError,"source drift"):
                m.helpers(m.HERE)
