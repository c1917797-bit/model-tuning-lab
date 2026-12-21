"""Counts, holes and interpretation of the native attention probes."""
from copy import deepcopy
import unittest

import compare26_fia as f


def case():
    zero=dict(total=0,target=[0]*6,draft=[0]*6)
    return dict(full=["a"]*6,single=["b"]*2,query="q",target_pair="b",
                repeats=[deepcopy(zero) for _ in range(5)],single_repeat=deepcopy(zero),geometry=zero)


class Audit(unittest.TestCase):
    def test_incomplete(self):
        c=case()
        c["repeats"].pop()
        with self.assertRaises(ValueError):
            f.summary({(3,19):c})

    def test_mismatch_digest(self):
        c=case()
        c["single"][1]="c"
        with self.assertRaises(ValueError):
            f.summary({(3,19):c})

    def test_unstable_excluded(self):
        c=case()
        c["full"][0]="d"
        for x in c["repeats"]:
            x.update(total=1,target=[0,0,0,0,0,1])
        c["geometry"].update(total=1,target=[0,0,0,0,0,1])
        c["target_pair"]="z"
        m=f.summary({(3,19):c})
        self.assertEqual(m["stable"],0)
        self.assertEqual(m["target_elements"],0)
        self.assertEqual(m["differing_full_repeats"],5)
        self.assertEqual(m["unstable"][0]["unique_after_first"],1)

    def test_geometry(self):
        c=case()
        c["target_pair"]="z"
        c["geometry"].update(total=1,draft=[0,0,0,0,0,1])
        m=f.summary({(2,31):c})
        self.assertEqual(m["changing_geometry_on_stable"],1)
        self.assertEqual(m["draft_elements"],1)
        self.assertEqual(m["target_elements"],0)


if __name__=="__main__":
    unittest.main()
