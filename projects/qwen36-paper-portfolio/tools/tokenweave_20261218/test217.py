import unittest
from attribute217 import coverage


class Tests(unittest.TestCase):
    def test_complete_reproduction(self):
        self.assertEqual(coverage({71:[1,3],122:[2]}, {71:[3,1],122:[2]}),[1,2,3])

    def test_partial_or_migrated(self):
        for bad in ({71:[1,3]}, {71:[1,3],122:[4]}, {71:[1,3],122:[2,2]},
                    {71:[1,2],122:[3]}):
            with self.assertRaises(ValueError):
                coverage({71:[1,3],122:[2]},bad)

    def test_conflicting_groups(self):
        for bad in ({71:[1,1],122:[2]}, {71:[1],122:[1]}):
            with self.assertRaises(ValueError):
                coverage(bad,bad)
