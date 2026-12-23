"""Check that diagnostics retain the frozen parser and execution results."""
import unittest
from cohort144 import classify


class Breakdown(unittest.TestCase):
    def test_missing_and_wrong(self):
        ds={}
        for value in (None,"D","B"):
            ok=value=="B"
            classify(ds,"B","MMLU",dict(correct=ok,finish="stop"),dict(prediction=value,correct=ok))
        self.assertEqual({k:v["count"] for k,v in ds["MMLU"]["B"].items()},
                         dict(unparsed=1,parsed_wrong=1,correct=1))

    def test_gsm_truncation_orthogonal(self):
        ds={}
        for ans in ("0","?","0"):
            classify(ds,"A","GSM8K",dict(correct=False,finish="length"),
                     dict(answer=ans,correct=False),"?")
        self.assertEqual(ds["GSM8K"]["A"],dict(parsed_wrong=dict(count=2,truncated=2),
                                               unparsed=dict(count=1,truncated=1)))

    def test_protected(self):
        ds={}
        for outcome in ("failed","timed_out","passed"):
            classify(ds,"A","HumanEval",dict(correct=outcome=="passed",protected=outcome,finish="stop"))
        self.assertEqual(len(ds["HumanEval"]["A"]),3)

    def test_inconsistent(self):
        for result in (dict(correct=True,prediction=None),dict(correct=False,prediction="A")):
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                classify({},"B","MMLU",dict(correct=True,finish="length"),result)
