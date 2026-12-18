import unittest
from tw_cost import metrics, WARM, TRIALS


class Cost(unittest.TestCase):
    def series(self):
        return [[dict(i=i,split=flag,ms=[1,rank+2,1] if flag else [rank+1],
                      total=rank+(4 if flag else 1),ok=True)
                 for i in range(WARM+TRIALS) for flag in (bool(i%2),not bool(i%2))]
                for rank in range(4)]

    def test_slowest_rank(self):
        a=self.series()
        a[0][0].update(ms=[20],total=20)
        result=metrics(a)
        self.assertEqual((result["native_ms"],result["two_serial_ms"],result["gather_restore_ms"]),(4,7,2))

    def test_reject(self):
        for update in ({"ok":False},{"total":float("inf")},{"split":True},{"ms":[0.1]}):
            a=self.series()
            a[1][0].update(update)
            with self.assertRaises(RuntimeError):
                metrics(a)


if __name__=="__main__":
    unittest.main()
