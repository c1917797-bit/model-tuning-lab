"""Offline guards for the outstanding HumanEval and GSM8K work, no device access."""
import unittest
from unittest.mock import patch
from pathlib import Path
import queue158 as c

class Recovery(unittest.TestCase):
    def test_scoring_route(self):
        for i in [6,11,12,13]:
            for arm in "AB":
                for prefix in ([c.q.PREFIX,"-B",Path("full151.py"),"score"],
                               [c.q.PREFIX,"-B","score142.py","collect","root","folder"]):
                    args=[*prefix,i,arm,"owner"]
                    with patch.object(c,"original") as call:
                        c.score_call(args,600)
                        expected=([c.q.PREFIX,"-B",c.CHECK/"rescore158.py",i,arm,"owner"]
                                  if i==12 or i==11 and len(prefix)==4 else args)
                        call.assert_called_once_with(expected,600)
    def test_plan_and_audit_do_not_switch(self):
        for args in [["python3","-B","serial142.py","plan","d",12],
                     ["python3","-B","serial142.py","audit","d",12,"A","owner"]]:
            with patch.object(c,"original") as call:
                c.score_call(args)
                call.assert_called_once_with(args,300)

    def test_prevent_replay(self):
        with patch.object(c,"guard"),patch.object(c,"finished5",return_value=True),\
             patch.object(c,"prior"),patch.object(c,"record",return_value={}),\
             patch.object(c.q,"HERE",c.Y),patch.object(c.q,"arm_run") as submit:
            for i,arm in [(11,"A"),(12,"A"),(10,"B")]:
                with self.assertRaises(ValueError):
                    c.one("unit",i,arm,0)
            submit.assert_not_called()

    def test_never_skip_prior_failure(self):
        with patch.object(c.q,"alive",return_value=False),patch.object(c.q,"read",return_value={"reason":"regression"}):
            with self.assertRaises(ValueError):
                c.finished5()

    def test_only_unsubmitted_arms_and_stop_on_loss(self):
        calls=[]
        def read(p):
            if p.name in ("terminal.json","failure.json"):
                return dict(utc=10)
            if p.name=="catalog.json":
                return dict(records=[dict(seconds=5002)]*123)
            if p.name=="32-6B.json":
                return dict(stop="regression")
            return dict(ready=320)
        with patch.object(c,"guard"),patch.object(c,"finished5",return_value=True),\
             patch.object(c,"prior"),patch.object(c.q,"left",return_value=33000),\
             patch.object(c.q,"read",side_effect=read),\
             patch.object(c,"dispatch",side_effect=lambda *a:calls.append(a[-1])):
            self.assertEqual(c.schedule("test"),"regression-32-6B")
        self.assertEqual(calls,["64-12B","32-6A","64-13A","32-6B"])

    def test_budget(self):
        self.assertFalse(c.q.enough(21752,9866,2))
        self.assertTrue(c.q.enough(21753,9866,2))
        self.assertTrue(c.q.enough(14000,5002,2))
