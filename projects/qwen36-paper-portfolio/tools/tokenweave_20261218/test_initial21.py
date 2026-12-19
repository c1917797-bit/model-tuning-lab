import unittest
from initial21 import classes


class TestGroups(unittest.TestCase):
    def test_only_measured_and_no_token_values(self):
        arms = {str(i):[dict(request=str(r), cached=0, ids=[1111]) for r in range(34)]
                for i in range(8)}
        arms["0"][0]["ids"] = [6666]
        arms["1"][6]["ids"] = [3333]
        arms["2"][6]["ids"] = [4444]
        self.assertEqual(classes(arms), {"request-04":[["0","3","4","5","6","7"],["1"],["2"]]})
        arms["2"][9]["request"] = "bad"
        with self.assertRaises(ValueError):
            classes(arms)
