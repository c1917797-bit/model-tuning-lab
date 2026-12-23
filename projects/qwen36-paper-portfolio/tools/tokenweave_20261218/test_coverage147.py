"""Synthetic tests only. No model, case data or generated code."""
import unittest
from copy import deepcopy
import background147 as bg
import serial147 as serial


def rows():
    return [dict(ordinal=i,task="MMLU",first_difference=None,arms=[
        dict(correct=False,missing=True,finish="stop",protected=None) for _ in range(2)])
        for i in range(26)]


class BackgroundTests(unittest.TestCase):
    def test_offsets(self):
        self.assertIsNone(bg.first([9,8],[9,8]))
        self.assertEqual(bg.first([9],[9,8]),2)
        self.assertEqual(bg.first([9,7],[9,8]),2)

    def test_misses_are_not_dropped(self):
        x=bg.summarize(rows(),{"MMLU":26})["MMLU"]
        self.assertEqual(x["missing"],[26,26])
        self.assertIsNone(x["loss_relative_pct"])
        self.assertEqual(x["count"],26)

    def test_regression_despite_tie(self):
        r=rows()
        for j in (0,1):
            r[j]["arms"][j].update(correct=True,missing=False)
            r[j]["first_difference"]=12
        z=bg.summarize(r,{"MMLU":26})["MMLU"]
        self.assertEqual(z["loss_pp"],0)
        self.assertEqual(z["regressions"],[0])
        self.assertEqual(z["gains"],[1])
        self.assertEqual(z["identical"],24)

    def test_bad_inputs(self):
        for r in [rows()[:-1],rows()]:
            r[1]["ordinal"]=0
            with self.assertRaises(ValueError):
                bg.summarize(r,{"MMLU":26})
        r=rows()
        r[0]["arms"][0]["correct"]=True
        with self.assertRaises(ValueError):
            bg.summarize(r,{"MMLU":26})

    def test_exclude_mixed_or_rebound(self):
        src=[dict(event="init",mode="measure",pid=11,logical=1,rank=1,physical=3,
                  sha=serial.VTC,native={}),
             dict(event="bound",rank=1,layers=[i for i in range(64) if i%4!=3])]
        pin=serial.sha256(b"{}").hexdigest()
        serial.headers(src,1,11,pin)
        for key,value in (("physical",2),("pid",22),("sha",""),("native",{"x":0}),("mode","verify")):
            new=deepcopy(src)
            new[0][key]=value
            with self.assertRaises(ValueError):
                serial.headers(new,1,11,pin)
        for data in (src[:1],src+[{"event":"mixed"}]):
            with self.assertRaises(ValueError):
                serial.headers(data,1,11,pin)
