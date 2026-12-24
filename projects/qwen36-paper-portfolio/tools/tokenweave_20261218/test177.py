"""Guard the S174 free numerical clock separately from native and timed clients."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock
import unittest
import long174
import client160


class Limits(unittest.TestCase):
    def test_quality_only(self):
        self.assertEqual(long174.LIMIT,{32:1450,64:2450})
        self.assertEqual(long174.client_limit(32,"free-numerical"),780)
        self.assertEqual(long174.client_limit(64,"free-numerical"),2000)
        self.assertEqual(long174.client_limit(64,"controlled-native-enqueue"),1500)
        self.assertEqual(long174.client_limit(32,"controlled-native-enqueue"),780)
        for k,intent in ((64,"paired"),(32,"timed"),(33,"free-numerical")):
            with self.assertRaises(ValueError):
                long174.client_limit(k,intent)
    def test_deadline_arguments(self):
        class Captured(Exception):
            pass
        for collector,args,cap in ((client160.collect,("slot","stamp"),1500),
                                   (long174.collect,("bound",),2000)):
            wire=SimpleNamespace(Deadline=Mock(side_effect=Captured))
            t=SimpleNamespace(wire=wire,k=64)
            with TemporaryDirectory() as d, self.assertRaises(Captured):
                collector(t,Path(d),4422,1234567,*args)
            wire.Deadline.assert_called_once_with(1234567,cap)

    def test_observed_verify_work(self):
        # Extrapolation for budget selection only, not a measured runtime.
        projected=68.5/12*273
        self.assertGreater(projected,1500)
        self.assertLess(projected+200,long174.client_limit(64,"free-numerical"))


if __name__=="__main__":
    unittest.main()
