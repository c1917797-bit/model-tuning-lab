import unittest

from shape196 import split


class Changes(unittest.TestCase):
    def test_partition(self):
        self.assertEqual(split([1, 3], [2, 3]), dict(recovered=[1],retained=[3],introduced=[2]))
        self.assertEqual(split([], []), dict(recovered=[],retained=[],introduced=[]))

    def test_no_double_count(self):
        with self.assertRaises(ValueError):
            split([1,1], [1])
