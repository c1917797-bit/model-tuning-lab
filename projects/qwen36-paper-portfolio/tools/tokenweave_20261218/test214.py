import unittest
from pathlib import Path
from cross213 import source, OLD
from observe214 import separate


class Evidence(unittest.TestCase):
    def test_receipt_windows(self):
        l=Path("data")/"latest"
        self.assertEqual(source(l,71),l.parent/OLD/"tw180-release.PXYluumt")
        self.assertEqual(source(l,14).parent,l)
        self.assertEqual(source(l,116),source(l,122))
        with self.assertRaises(ValueError):
            source(l,17)

    def test_two_step_tail(self):
        trace=[(0,1,896,0,0),(1,1,82,0,0),(2,0,0,1,2),(3,1,896,0,0),(4,1,82,0,0)]
        p=[0]*978
        x=separate(trace,[[p]],p,2)
        self.assertEqual(x,dict(boundaries=[0,3],barrier=[896,82],gaps=[0]))
        with self.assertRaises(ValueError):
            separate(trace,[[p]],p,1)
        with self.assertRaises(ValueError):
            separate(trace[:-1],[[p]],p,2)

    def test_unexplained_gap(self):
        trace=[(0,1,82,0,0),(1,0,0,1,2),(2,1,978,0,0)]
        p=[0]*978
        with self.assertRaises(ValueError):
            separate(trace,[[p]],p,2)
