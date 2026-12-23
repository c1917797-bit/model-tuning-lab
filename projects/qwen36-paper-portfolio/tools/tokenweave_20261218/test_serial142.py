"""Queue coverage tests use synthetic scores and never submit an owner."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import json

import queue142 as q
import serial142 as run
import score142 as grade


class Protocol(unittest.TestCase):
    def pair(self, a, b, same=False):
        spec=dict(task="MMLU", first_ordinal=15435, count=90)
        def side(key, correct):
            rows=[dict(ordinal=i+15435,correct=i in correct,ids=str(i) if same else key+str(i)) for i in range(90)]
            return dict(index=122,arm=key,spec=spec,task="MMLU",scored=rows,correct=len(correct),
                        full=False,proof=None if key=="A" else {"resident":692})
        return side("A",a),side("B",b),122,spec

    def test_loss(self):
        v=grade.compare(*self.pair([0,5],[2,5,8]))
        self.assertEqual(v["right_to_wrong"],[15435])
        self.assertEqual(v["wrong_to_right"],[15437,15443])
        self.assertFalse(v["non_regression"])
        self.assertFalse(v["full"] or v["lossless"] or v["formal"])
        self.assertEqual(v["relative_loss_pct"],-50)

    def test_zero(self):
        v=grade.compare(*self.pair([],[],True))
        self.assertIsNone(v["relative_loss_pct"])
        self.assertEqual(v["identical"],90)
        self.assertTrue(v["non_regression"])

    def test_reject(self):
        for fault in ("offset","order","coverage","task"):
            a,b,i,spec=self.pair([],[])
            if fault=="offset":
                b["index"]=1
            if fault=="order":
                b["scored"].reverse()
            if fault=="coverage":
                b["proof"]["resident"]=691
            if fault=="task":
                b["task"]="GSM8K"
            with self.assertRaises(ValueError):
                grade.compare(a,b,i,spec)

    def test_lease(self):
        seconds=run.seconds(dict(count=128,task="GSM8K"))
        total=2*(seconds+700+q.HANDOFF)
        self.assertFalse(q.enough(total,seconds,2))
        self.assertTrue(q.enough(total+1,seconds,2))
        self.assertFalse(q.enough(-1,seconds,1))

    def test_no_owner_on_exhaustion(self):
        with patch.object(q,"left",return_value=60), patch.object(q.subprocess,"check_output") as proc:
            self.assertFalse(q.wait_for_slot("test",0,2000,1))
            proc.assert_not_called()

    def test_grading_failure_stops(self):
        with patch.object(q,"verify"),patch.object(q,"check_prior",return_value=True),\
             patch.object(q,"first",return_value={"non_regression":False}),patch.object(q,"arm_run") as call,\
             patch.object(q,"log"):
            self.assertEqual(q.continue_after_zero([], "x"),"regression-S141")
            call.assert_not_called()

    def test_repeat_owner(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            tag=grade.tag(4,"A")
            (root/(tag+".present")).mkdir()
            with patch.object(q,"R",root),patch.object(q,"left",return_value=30000),\
                 patch.object(q.subprocess,"check_output") as proc:
                with self.assertRaises(ValueError):
                    q.wait_for_slot(tag,0,5000,2)
                proc.assert_not_called()

    def test_atomic_results(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"summary"
            q.save(path,{"answer":1})
            with self.assertRaises(FileExistsError):
                q.save(path,{"answer":2})
            self.assertEqual(json.loads(path.read_bytes()),{"answer":1})
