import unittest

from context329 import spans, local, inside, full_reuse
from tree262 import signature


class TestContext(unittest.TestCase):
    def test_only_unique_reuse(self):
        sizes = [1050, 1000]
        self.assertEqual(full_reuse(sizes, [(2,258,0,0)], 1792), [(0,0,154,258),(0,154,258,258)])
        self.assertIsNone(full_reuse(sizes, [(2,1154,0,0)], 896))
        self.assertIsNone(full_reuse([896], [(1,896,0,0)], 896))

    def test_offsets(self):
        rows = spans([111,212,340],[(1,111,0,0),(2,552,1,2),(0,0,2,2)],0)
        self.assertEqual(rows,[(0,0,111,111),(1,2,214,554),(1,214,554,554)])

    def test_aggregate_is_not_worker_trace(self):
        for steps,gap in [([(2,211,0,0)],0), ([(2,212,0,0)],896),
                          ([(1,111,0,0),(1,101,2,3)],0), ([(1,111,0,0)],0)]:
            self.assertIsNone(spans([111,101],steps,gap))

    def test_window_across_partial_rows(self):
        classes = list(range(12))
        for lo,hi,n in [(0,1,98),(2,270,2982),(2681,2982,2982),(400,504,933)]:
            parts = local((0,lo,hi,n),classes)
            for i in range(hi-lo):
                got = []
                start = 0
                for stop,tag in parts:
                    if i*5120<stop and (i+1)*5120>start:
                        got.append((tag,min(5120,stop-5120*i)))
                    start = stop
                self.assertEqual(got,signature(lo+i,n,classes))

    def test_duplicates(self):
        req = {"prompt":[[1]*128,[2]*171,[1]*128]}
        seq = [([1],"x","stop",None),([1],"x","stop",None),([1,2],"x","stop",None)]
        pos = spans([128,171,128],[(3,427,0,0)],0)
        rec, = inside(req,seq,321,pos,list(range(12)))
        self.assertEqual((rec["pair"],rec["first_difference"]),([321,323],2))
        self.assertTrue(rec["same_step"])
        self.assertEqual(rec["k64_rows"],128)


if __name__ == "__main__":
    unittest.main()
