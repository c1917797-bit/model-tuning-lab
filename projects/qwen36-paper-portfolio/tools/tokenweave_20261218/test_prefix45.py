"""Prefix-only checks. No import of a model or its service."""
import unittest
import prefix45


def sample(size):
    return (dict(ranks=[list(range(size)) for _ in range(4)]),
            [dict(rows=[["x",n,1,0]],results=[[1,n]]) for n in range(size)])


class Prefix(unittest.TestCase):
    def setUp(self):
        self.b,self.r = sample(5),sample(4)
        self.r[1][2]["rows"].append(["y",30,3,0])
        self.r[1][2]["results"].append([0,2])
        self.r[1][3]["results"][0][1] = -1
        for seq in self.r[0]["ranks"]:
            seq[2] += 1

    def test_limit(self):
        report = prefix45.compare(self.b,self.r)
        self.assertEqual((report["common_steps"],report["first_results_by_slot"],
                          report["first_result_change_for_same_logical_row"]), (2,3,4))
        self.assertFalse(report["admissible"])
        self.assertEqual(report["active_digests_per_arm"],1024)

    def test_reject_earlier_value(self):
        self.b[0]["ranks"][2][1] = 90
        with self.assertRaises(ValueError):
            prefix45.compare(self.b,self.r)

    def test_reject_sampler_drift(self):
        self.r[1][0]["results"] = [[2,9]]
        with self.assertRaises(ValueError):
            prefix45.compare(self.b,self.r)

    def test_reject_truncation_or_same_layout(self):
        self.r[0]["ranks"][2].pop()
        for other in (self.r,self.b):
            with self.assertRaises(ValueError):
                prefix45.compare(self.b,other)


if __name__ == "__main__":
    unittest.main()
