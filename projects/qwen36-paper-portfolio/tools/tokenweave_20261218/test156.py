import json
from pathlib import Path
import tempfile
import unittest

import cohort156 as a
from test151 import side


def pair(i):
    x,y=side("A"),side("B")
    for z in x,y:
        z["index"]=i
        z["owner"]=a.f.tag(i,z["arm"])+".test"
        z["spec"]["first_ordinal"]=2*i
        for row in z["scored"]:
            row["ordinal"]+=2*i
    return dict(index=i,plan=dict(spec=x["spec"])),(x,y,a.f.compare(x,y,i,x["spec"]))


class Prefix(unittest.TestCase):
    def test_rollup(self):
        records,pairs=zip(pair(0),pair(1))
        v=a.aggregate(records,pairs)
        self.assertEqual(v["by_task"]["GSM8K"]["correct"],[2,2])
        self.assertEqual(v["paired_cases"],4)
        self.assertFalse(any(v[k] for k in ("lossless","mixed_path_verified","formal","all_cases_read")))
        self.assertEqual(v["remaining"],15521)

    def test_no_offsetting_errors(self):
        record,(x,y,old)=pair(0)
        for row in y["scored"]:
            row["correct"]=not row["correct"]
            row["ids"]="0"*64
        with self.assertRaises(ValueError):
            a.aggregate([record],[(x,y,old)])
        summary=a.aggregate([record],[(x,y,a.f.compare(x,y,0,x["spec"]))])["by_task"]["GSM8K"]
        self.assertEqual(summary["loss_pp"],0)
        self.assertEqual(summary["right_to_wrong"],[0])
        self.assertFalse(summary["observed_non_regression"])

    def test_no_duplicate_or_gap(self):
        records,pairs=zip(pair(0),pair(1))
        for bad in ([],pairs[1:],pairs[::-1],pairs[:1]*2):
            with self.assertRaises(ValueError):
                a.aggregate(records,bad)

    def test_manifest(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t)
            for name in ("plan.json","A.log","B.log","compare.json","native.evidence","candidate.evidence"):
                (d/name).write_bytes(b"ok")
            for arm,name in zip("AB",("native","candidate")):
                (d/(arm+".score.json")).write_text(json.dumps(dict(owner=name)))
            lines=[a.common.digest(p)+"  "+p.name+"\n" for p in d.iterdir()]
            path=d/"results.sha256"
            path.write_text("".join(lines))
            self.assertEqual(a.manifest(d),a.common.digest(path))
            for bad in (lines[1:],lines+lines[:1],lines+["a  ../other"]):
                path.write_text("".join(bad))
                with self.assertRaises(ValueError):
                    a.manifest(d)
