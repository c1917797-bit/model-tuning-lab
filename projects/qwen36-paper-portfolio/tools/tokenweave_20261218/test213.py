import unittest
from cross213 import deltas, diff


class CrossProfile(unittest.TestCase):
    def test_net_hides_migration(self):
        a,b=([1],"stop"),([2],"stop")
        result=deltas({0:a,1:a,2:a},{0:b,1:a,2:b},{0:a,1:b,2:b})
        self.assertEqual(result,dict(recovered=[0],introduced=[1],unresolved=[2]))

    def test_coverage(self):
        with self.assertRaises(ValueError):
            diff({1:([1],"stop")},{2:([1],"stop")})

    def test_stop(self):
        with self.assertRaises(ValueError):
            diff({1:([1],"stop")},{1:([1],"length")})
