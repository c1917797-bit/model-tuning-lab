import unittest
from prefill185 import predict, bounds


class Replay(unittest.TestCase):
    def test_tail_and_full_budget(self):
        rows, ends = predict([896]*8+[897,505],9)
        self.assertEqual(rows,[[9,8064,0,0],[2,506,8,16]])
        self.assertEqual(ends,[1]*8+[2,2])

    def test_only_first_count_changes(self):
        r1,e1 = predict([525,552]+[800]*10,1)
        r2,e2 = predict([525,552]+[800]*10,2)
        self.assertEqual((e1[-1],e2[-1]),(3,2))
        self.assertEqual((r1[1],r2[1]),([10,7752,1,2],[10,8000,2,4]))

    def test_fail_closed(self):
        for lengths,n in [([1792],1),([0],1),([896]*10,10),([10],2)]:
            with self.assertRaises(ValueError):
                predict(lengths,n)

    def test_prior_only(self):
        from prefill185 import volumes
        p = [9]*910
        seen = set()
        self.assertEqual(volumes([p,p],seen,0),[910,910])
        self.assertIsNone(volumes([p,p],seen,896))
        self.assertEqual(volumes([p,[8]*910],seen,896),[14,910])
        with self.assertRaises(ValueError):
            volumes([p],seen,895)

    def test_aggregate_cannot_identify_order(self):
        # Exchanging two inputs of equal length is invisible to this audit.
        self.assertEqual(predict([700,700,780],1)[0],[[1,700,0,0],[2,1480,1,2]])

    def test_mtp_bounds(self):
        self.assertEqual(bounds(5,1),[5,5])
        self.assertEqual(bounds(4,27),[17,30])
        self.assertEqual(bounds(5,28),[19,32])
        with self.assertRaises(ValueError):
            bounds(0,27)
