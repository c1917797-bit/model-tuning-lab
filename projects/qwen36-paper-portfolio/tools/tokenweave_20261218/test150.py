"""Synthetic checks of sealed wheel construction and Q32 quality, no device required."""
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import unittest
from zipfile import ZipFile
from copy import deepcopy
import wheel150 as release
import smoke150 as smoke
import launch150 as relay


def grade(arm):
    items=[]
    for key,task in zip([0,1,1319,1320,1483,1484],
                        [t for t in smoke.s.SCORED for _ in range(2)]):
        items.append(dict(ordinal=key,task=task,correct=key%2==0,digest="0"*64,
                          finish="stop",missing=False))
    return dict(owner="tw150-q1"+arm.lower()+".mock",arm=arm,
                hits=None if arm=="A" else {"pids":[1,2,3,4]},
                requests=32,digests=["1"*64]*32,wave=smoke.s.FROZEN,scored=items)


class Suite(unittest.TestCase):
    def test_artifacts(self):
        files={k:b"pass\n" for k in release.MODULES}
        files[release.INFO+"entry_points.txt"]=release.HOOK
        files[release.INFO+"METADATA"]=release.META
        first=release.wheel(files,32)
        self.assertEqual(first,release.wheel(dict(reversed(list(files.items()))),32))
        self.assertNotEqual(first,release.wheel(files,64))
        with ZipFile(BytesIO(first)) as z:
            self.assertEqual(z.read(release.INFO+"entry_points.txt"),release.HOOK)
            rows=list(csv.reader(StringIO(z.read(release.INFO+"RECORD").decode())))
            self.assertEqual({r[0] for r in rows},set(z.namelist()))
            for n,h,size in rows[:-1]:
                got=release.base64.urlsafe_b64encode(sha256(z.read(n)).digest()).decode().rstrip("=")
                self.assertEqual((h,int(size)),("sha256="+got,len(z.read(n))))
        with self.assertRaises(ValueError):
            release.wheel(dict(files,other=b"untrusted"),32)

    def test_native_scope(self):
        a=dict(port=13,argv=["serve","--port","13","--max-model-len","33280"])
        self.assertEqual(smoke.command(a,17),["serve","--port","17","--max-model-len","33280"])
        self.assertEqual(a["argv"][2],"13")
        a["argv"][-1]="66048"
        with self.assertRaises(ValueError):
            smoke.command(a,17)

    def test_tied_totals_cannot_hide_regressions(self):
        a,b=grade("A"),grade("B")
        self.assertTrue(relay.pair(a,b)["all_tasks_preserved"])
        b["scored"][0].update(correct=False,digest="2"*64)
        b["scored"][1].update(correct=True,digest="3"*64)
        pair=relay.pair(a,b)
        self.assertFalse(pair["all_tasks_preserved"])
        stats=pair["tasks"]["GSM8K"]
        self.assertEqual(stats["loss_pp"],0)
        self.assertEqual(stats["right_to_wrong"],[0])
        self.assertFalse(pair["lossless"] or pair["formal"] or pair["full"])

    def test_no_substitution(self):
        a,b=grade("A"),grade("B")
        for field,value in (("wave","x"),("owner","other"),("requests",31),
                            ("hits",dict(pids=[1,1,2,3]))):
            wrong=deepcopy(b)
            wrong[field]=value
            with self.assertRaises(ValueError):
                relay.pair(a,wrong)
