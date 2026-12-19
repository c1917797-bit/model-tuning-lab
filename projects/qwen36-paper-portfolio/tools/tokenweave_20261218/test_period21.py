import unittest
import period21 as p


class TestPeriod(unittest.TestCase):
    def test_strictly_before_and_no_lookahead(self):
        a = list(range(24))*21+[0]*8
        self.assertFalse(p.repeated(a,47))
        self.assertTrue(p.repeated(a,48))
        b = a[:48]+[-1]+a[49:]
        r = p.measure(a,b)
        self.assertEqual((r["compared_output_positions"],r["after_repeat"],
                          r["only_A_continues"],r["shortest_period_24"]),(49,1,1,1))
        self.assertEqual(p.measure(b,a)["only_B_continues"],1)
        self.assertEqual(p.measure(a[:48]+[-2]+a[49:],b)["both_leave"],1)

    def test_exact_and_earliest(self):
        a = [1]*512
        self.assertEqual(p.measure(a,a)["after_repeat"],464)
        r = p.measure(a,[2]+a[1:])
        self.assertEqual((r["compared_output_positions"],r["first_after_repeat"]),(1,0))
        self.assertEqual(r["first_token_mismatch"],1)
        self.assertEqual(p.measure(a,a[:-1]+[2])["shortest_period_24"],0)
        with self.assertRaises(ValueError):
            p.measure(a, a[:-1])

    def test_witness_requires_the_same_prefix(self):
        a = [dict(request=str(i), cached=12, ids=[1]*512) for i in range(34)]
        b,c = [[dict(r) for r in a] for _ in range(2)]
        b[2]["ids"] = c[2]["ids"] = [4]+[1]*511
        b[3]["ids"] = [2,3]+[1]*510
        c[3]["ids"] = [1,3]+[1]*510
        c[4]["ids"] = [4]+[1]*511
        w = p.witness(a,b,c)
        self.assertEqual(w["counts"], dict(exact=29, A2_also_emitted=1,
                                          A2_diverged_earlier=1, same_prefix_unwitnessed=1))
        self.assertEqual(w["first_output_unwitnessed"], ["request-02"])

    def test_exclude_warm_and_refuse_cache_drift(self):
        a = [dict(request=str(i), cached=12, ids=[1]*512) for i in range(34)]
        b = [dict(r) for r in a]
        b[0]["ids"] = [2]*512
        self.assertEqual(p.compare(a,b)["exact"],32)
        b[2]["cached"] = 0
        with self.assertRaises(ValueError):
            p.compare(a,b)
