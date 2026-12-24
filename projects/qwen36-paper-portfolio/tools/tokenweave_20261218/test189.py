import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cohort189 import classify,attach,ready


def group(first,n=1,m=0):
    pre=[(n,n*100,0,0)]
    return dict(first=first,request=str(first),prefill=pre,gap=0,steps=pre+[(0,0,1,1)]*m)


class Cohorts(unittest.TestCase):
    def test_partial_final_packet(self):
        a=[group(3),group(35),group(67)]
        b=[group(3),group(35,2),group(67,1,1)]
        packets=classify(a,b,3,93)
        result=attach(packets,[3,35,92],3,93)
        self.assertEqual(result["same"],[3,92])
        self.assertEqual(result["different"],[35])
        self.assertEqual(result["same_full"],[3])
        self.assertEqual(result["exceptions"][-1]["count"],26)

    def test_unknown_does_not_pass(self):
        r=attach(None,[3],3,93)
        self.assertEqual((r["unknown"],r["same"],r["different"]),([3],[],[]))

    def test_fail_closed(self):
        for other in ([],[group(4)],[dict(group(3),request="other")]):
            with self.assertRaises(ValueError):
                classify([group(3)],other,3,35)
        for ids in ([3,3],[2],[35]):
            with self.assertRaises(ValueError):
                attach(None,ids,3,35)

    def test_complete_event(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"queue.log"
            line=json.dumps(dict(index=26,profile=32,event="paired"))
            p.write_text("warning\n"+line+"\n"+line)
            self.assertEqual(ready(p.parent),{(26,32)})
            with p.open("a") as f:
                f.write("\n")
            with self.assertRaises(ValueError):
                ready(p.parent)
