import datetime as dt
import unittest

from cost130 import start_seconds


class Wall(unittest.TestCase):
    def setUp(self):
        self.open = int(dt.datetime(2026,12,22,23,59,tzinfo=dt.timezone.utc).timestamp())
        self.first = b"INFO 12-23 00:01:05 [loggers.py:185] Engine 000: Iteration(0): 1 context"

    def test_owner_crosses_midnight(self):
        self.assertEqual(start_seconds(self.open,self.open+240,[self.first]),125)

    def test_missing_is_unknown(self):
        self.assertIsNone(start_seconds(self.open,self.open+240,
            [self.first.replace(b"(0)",b"(1)")]))

    def test_duplicate_or_outside(self):
        with self.assertRaises(ValueError):
            start_seconds(self.open,self.open+240,[self.first,self.first])
        with self.assertRaises(ValueError):
            start_seconds(self.open,self.open+120,[self.first])
