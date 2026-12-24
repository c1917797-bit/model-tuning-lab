"""Offline admission boundary tests. Never start a service."""
import unittest
from unittest.mock import patch
import slot163 as x

class Last(unittest.TestCase):
    def test_strict_windows(self):
        for arm,minimum in (("A",3160),("B",1745)):
            self.assertFalse(x.enough(minimum,arm))
            self.assertTrue(x.enough(minimum+1,arm))
        self.assertGreaterEqual(x.MIN_A-x.LIMIT-310-35,x.MIN_B)
        self.assertGreater(x.MIN_B+180-35-1,1888)
        self.assertGreater(x.MIN_B,x.LIMIT+95+310+35)
        with self.assertRaises(ValueError):
            x.enough(9000,"C")

    def test_predecessor_live_or_failure(self):
        with patch.object(x.q,"alive",return_value=True),patch.object(x.q,"read") as read:
            self.assertIsNone(x.boundary())
            read.assert_not_called()
        with patch.object(x.q,"alive",return_value=False),patch.object(x.q,"read",return_value={"reason":"regression-13"}):
            with self.assertRaises(ValueError):
                x.boundary()

    def test_no_submission_on_bound(self):
        with patch.object(x.q,"left",return_value=x.MIN_A),patch.object(x.q,"log"),patch.object(x.sp,"run") as process:
            self.assertIsNone(x.submit("test",{},"A",0))
            process.assert_not_called()
