import unittest
from boundary216 import shifted


class AdmissionTests(unittest.TestCase):
    def test_only_one_changed_wave(self):
        order=list(range(32))
        a=[order[:1],order[1:29],order[29:]]
        b=[order[:1],order[1:30],order[30:]]
        self.assertEqual(shifted(a,b,15467),[15496])
        self.assertEqual(shifted(b,a,15467),[15496])

    def test_no_change(self):
        self.assertEqual(shifted([[1],[2,2]],[[1],[2,2]],10),[])

    def test_reorder_missing_or_empty(self):
        for other in ([[1],[3,2]],[[1],[2]],[[1],[],[2,3]]):
            with self.assertRaises(ValueError):
                shifted([[1],[2,3]],other,10)
