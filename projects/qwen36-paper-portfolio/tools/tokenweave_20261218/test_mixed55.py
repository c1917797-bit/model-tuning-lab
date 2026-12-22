import unittest

from mixed55 import layer, sample, summarize


def events(total, pre):
    e = dict(done=total)
    for i in (3, 4, 5):
        a = (i - 3) * 3
        e.update({f"{i}/gdn.start":a, f"{i}/fla.start":a+pre,
                  f"{i}/fla.end":a+1.9, f"{i}/gdn.end":a+2})
    return e


class MixedTest(unittest.TestCase):
    def test_limit(self):
        self.assertAlmostEqual(layer(events(10,.2),4),.2)
        self.assertEqual(layer(events(10,1.7),3),1)

    def test_invalid(self):
        for pre in (float("nan"), -1, 2):
            with self.assertRaises(ValueError):
                layer(events(10, pre), 3)

    def test_migration(self):
        rows = [events(11,1.3), events(10,.1), events(9,.4), events(9,.9)]
        m = [dict(whole=e["done"],gdn=6,fla=3) for e in rows]
        stat = dict(slow_rank=0,slow_rank_ms=m[0],n=7200)
        rec = sample(rows,m,stat)
        self.assertEqual(rec["after_rank"],1)
        self.assertAlmostEqual(rec["any_branch_ms"],1.3)
        stat["n"] = 7722
        second = sample(rows,m,stat)
        self.assertEqual(second["only_7168_ms"],0)
        b = summarize([rec,second], 68, 112, 16.765)
        self.assertAlmostEqual(b["possible_7168"]["per_hit_ms"],9.75)
        self.assertAlmostEqual(b["all_shapes"]["extrapolated_s"],1.326)
        stat["slow_rank"] = 2
        with self.assertRaises(ValueError):
            sample(rows,m,stat)

    def test_missing_rank(self):
        with self.assertRaises(ValueError):
            sample([],[],{})


if __name__ == "__main__":
    unittest.main()
