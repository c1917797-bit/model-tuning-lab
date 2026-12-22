"""Pair selection and attribution are verified independently of model output."""
import unittest
import pieces43 as p
from test_sensitivity43 import timeline


class Times(unittest.TestCase):
    def test_slow_is_not_always_overlap(self):
        e=timeline(False,1.,1.)
        f=timeline(True,.5,.5)
        rows=p.summarize([(e,f)]*3)
        self.assertEqual(len(rows),15)
        first=next(x for x in rows if x["op"]=="o" and x["piece"]==0)
        self.assertEqual(first["overlap_count"],0)
        self.assertEqual(first["slower"],3)
        second=next(x for x in rows if x["op"]=="o" and x["piece"]==1)
        self.assertEqual(second["overlap_count"],3)
        self.assertEqual(second["hccl"],.5)
        self.assertEqual(second["norm"],.5)
        self.assertEqual(second["delta"],.5)

    def test_reject_concurrent_in_serial_measurement(self):
        with self.assertRaisesRegex(ValueError,"overlap accounting"):
            p.paired(timeline(),timeline(),("o",1))


if __name__=="__main__":
    unittest.main()
