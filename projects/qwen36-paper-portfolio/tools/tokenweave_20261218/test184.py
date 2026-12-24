import unittest

from four184 import LABELS,compare


def fixture():
    data={}
    for i,k in enumerate(LABELS):
        alternate=i==2
        item=dict(ordinal=4,ids=str(alternate),last=True if alternate else None,
                  finish="stop" if alternate else "length",length=73 if alternate else 2048,
                  correct=False,missing=True)
        wave=dict(first=4,request="request",n=1,steps=11 if alternate else 12,
                  prefill=[[1,4,0,0]],gap=0,direct=0)
        data[k]=dict(audit=k,groups=[wave],score=dict(owner="owner-"+k,scored=[item],
                     release="launch",spec=dict(first_ordinal=4,count=1)))
    return data


class FourArms(unittest.TestCase):
    def test_keep_free_result(self):
        d=compare(fixture())
        self.assertEqual(len(d["pairs"]),6)
        self.assertEqual(d["pairs"]["64A-64B"]["changed"],1)
        self.assertEqual(d["pairs"]["32A-64B"]["changed"],0)
        self.assertEqual(d["changes"][0]["last"],[None,None,True,None])
        self.assertFalse(d["lossless"] or d["formal"])

    def test_incomplete(self):
        data=fixture()
        del data["64B"]
        with self.assertRaises(ValueError):
            compare(data)

    def test_unmatched_inputs(self):
        data=fixture()
        data["32B"]["groups"][0]["request"]="different"
        with self.assertRaises(ValueError):
            compare(data)
