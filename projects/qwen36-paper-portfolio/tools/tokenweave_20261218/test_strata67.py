import unittest

import cache41
import test_cross67 as fixture
import trace63
from strata67 import layers_at_step


class Partitions(unittest.TestCase):
    def test_partitions_distinguish_early_and_late(self):
        arms=[fixture.fixture() for i in range(4)]
        fixture.alter(arms[2],(800,58,"ssm"),[3])
        for a in (arms[2],arms[3]):
            fixture.alter(a,(822,4,"ssm"),range(4))
        fixture.alter(arms[3],(822,12,"conv"),[2])
        y=layers_at_step(trace63,arms,cache41.LAYERS,849)
        self.assertEqual(y["pre_822"],{"800_L58_ssm":["AAAA"]*3+["AABA"]})
        self.assertEqual(y["by_rank_partition_822"]["AABB AABB AABB AABB"]["ssm"],[4])
        self.assertEqual(y["first_changed_822"]["native"]["ssm"]["layer"],4)
        self.assertIsNone(y["first_changed_822"]["S64"]["ssm"])
        self.assertEqual(y["first_changed_822"]["S64"]["conv"]["layer"],12)

    def test_short_prefix(self):
        with self.assertRaises(ValueError):
            layers_at_step(trace63,[None]*4,cache41.LAYERS,821)
