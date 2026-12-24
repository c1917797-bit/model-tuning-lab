"""Scheduling checks only, no MAIN jobs or model inference."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import queue161 as t

class Tail(unittest.TestCase):
    def test_limits(self):
        for durations,original,expect in [([896,903],6410,1500),([459,461],2270,1500),
                                           ([2097,2099],9866,2894),([970,968],9866,1500),
                                           ([2099,2099],2200,2200)]:
            self.assertEqual(t.cap(durations,original),expect)
        for bad in ([0,200],[True,10],[44],[80,2100]):
            with self.assertRaises(ValueError):
                t.cap(bad,2000)

    def test_wait_while_peer_alive(self):
        with patch.object(t.q,"alive",return_value=True),patch.object(t.q,"read") as read:
            self.assertFalse(t.done())
            read.assert_not_called()

    def test_checked_handoff(self):
        with TemporaryDirectory() as tmp,patch.object(t,"OLD",Path(tmp)),\
             patch.object(t.q,"alive",return_value=False),patch.object(t.r,"prior") as prior:
            d=Path(tmp)
            (d/"terminal.json").write_text(json.dumps(dict(reason="regression-32-10B")))
            with self.assertRaises(ValueError):
                t.done()
            (d/"terminal.json").write_text(json.dumps(dict(reason="window-or-catalog-limit-review")))
            line=lambda k:json.dumps(dict(event="budget",key=k))+"\n"
            (d/"queue.log").write_text(line("64-15A")+line("32-10A"))
            with self.assertRaises(ValueError):
                t.done()
            prior.assert_not_called()
            (d/"queue.log").write_text(line("64-15A")+line("32-11A"))
            (d/"32-10B.json").write_text(json.dumps(dict(ready=1023)))
            self.assertTrue(t.done())
            self.assertEqual(prior.call_count,2)

    def test_budget_admission(self):
        # No model or MAIN execution if both arms plus all reserves do not fit.
        with patch.object(t.q,"left",return_value=5020),patch.object(t.q,"log"),\
             patch.object(t.sp,"run") as process:
            self.assertIsNone(t.arm_run("test",dict(index=11),"A",0,1500))
            process.assert_not_called()
        self.assertTrue(t.q.enough(5021,1500,2))

    def test_no_submission_after_predecessor_fault(self):
        with patch.object(t,"initial",return_value=[]),patch.object(t.q,"save"),patch.object(t.q,"left",return_value=7200),\
             patch.object(t.q,"log"),patch.object(t,"done",side_effect=ValueError("old failure")),\
             patch.object(t,"arm_run") as submit:
            with self.assertRaisesRegex(ValueError,"old failure"):
                t.run("test")
            submit.assert_not_called()
