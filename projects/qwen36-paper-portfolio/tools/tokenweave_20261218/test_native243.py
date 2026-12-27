import json
import unittest

from native243 import compare, GROUPS


def sample():
    values = ([92, 92, 92, 92, 92], [92, 92, 93, 93, 93], [92, 93, 93, 92, 94])
    return [([dict(first=11, request="same", prefill=[(1, 200, 0, 0)], gap=0)],
             {11+i: ([820012, x], "stop") for i, x in enumerate(v)}) for v in values]


class NativeRepeat(unittest.TestCase):
    def test_partition_and_bound(self):
        arms = sample()
        arms[1][0][0]["gap"] = 896
        r = compare(arms, 5)
        self.assertEqual(r["counts"], dict.fromkeys(GROUPS, 1))
        self.assertEqual(r["fixed_output"], dict(comparisons=10, minimum_mismatches=3,
                                                 observed_mismatches=6))
        self.assertEqual(r["pairs"]["AA_repeat"]["same_layout_different"], 3)
        self.assertEqual(r["pairs"]["AB"]["same_layout_different"], 0)
        self.assertNotIn("820012", json.dumps(r))

    def test_prefix_and_finish(self):
        arms = sample()
        arms[1][1][11] = ([820012], "stop")
        self.assertEqual(compare(arms, 5)["changes"][0]["first_difference"]["AB"], 2)
        arms[1][1][11] = ([820012, 92], "length")
        with self.assertRaises(ValueError):
            compare(arms, 5)

    def test_bad_packet_or_extra_row(self):
        arms = sample()
        arms[2][0][0]["request"] = "changed"
        with self.assertRaises(ValueError):
            compare(arms, 5)
        arms = sample()
        arms[2][1][16] = ([92], "stop")
        with self.assertRaises(ValueError):
            compare(arms, 5)
