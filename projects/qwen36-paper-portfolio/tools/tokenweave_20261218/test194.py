import unittest

from cross194 import compare


class Cross(unittest.TestCase):
    def test_equal_or_mixed(self):
        a,b,c=[[1],[2,4],[3],[5]],[[1],[2,5],[6],[7]],[[2],[2,5],[3],[9]]
        self.assertEqual(compare(a,b,c),{"changed":3,"matches":{"A":1,"B":1,"other":1},"first":[2,1,1]})
        self.assertEqual(compare(a,a,b)["changed"],0)

    def test_prefix_divergence(self):
        self.assertEqual(compare([[1]],[[1,2]],[[1,2]])["first"],[2])
        self.assertEqual(compare([[1,2]],[[1]],[[1]])["first"],[2])

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            compare([[1]],[],[[1]])
        with self.assertRaises(ValueError):
            compare([[1]],[[2]],[])
