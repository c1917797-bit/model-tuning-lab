import unittest
from whole25 import route
from test_path25 import pair


class Retrospective(unittest.TestCase):
    def test_uniform_policy(self):
        self.assertEqual(route(pair([20,20,18],[20,20,20])),"ceil4")
        self.assertEqual(route(pair([20,19,18],[2,2,2])),"native")

    def test_no_matching_whole_policy(self):
        self.assertIsNone(route(pair([20,19,18],[20,20,18])))
        self.assertIsNone(route(pair([20,20,18],[14,14,14])))
