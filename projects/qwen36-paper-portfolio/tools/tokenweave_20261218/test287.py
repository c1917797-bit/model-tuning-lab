import unittest
from unittest.mock import patch
import gaps286
import hops287 as h


class Receiver(unittest.TestCase):
    def row(self, k=1, **kw):
        base = 100*k
        data = dict(tag=bytes([k])*16, pid=3, tid=6, poll_start=base, poll_end=base+3,
                    poll_cpu=base+1, poll_exit=base+2)
        data.update(kw)
        return tuple(data.values()) + tuple(base+j for j in (5,8,4,6,9,13,9,11))

    def buf(self,*rows):
        return b"".join(h.ROW.pack(*r) for r in rows) + bytes(h.ROW.size*(h.LIMIT-len(rows)))

    def test_bad_trace(self):
        for buf in (b"", self.buf(), self.buf(self.row(),self.row()),
                    self.buf(self.row(),self.row(2, tid=4)), self.buf(self.row(poll_end=124)),
                    self.buf(self.row(),self.row(2, tag=bytes([1])*16))):
            with self.assertRaises(ValueError):
                h.decode(buf)

    def test_bind(self):
        s = h.decode(self.buf(self.row(),self.row(2)))
        core = [(*r[:3],r[3]+19,r[3]+19,r[3]+22,r[3]+14,r[3]+15) for r in s]
        api = [(r[0],8,9,r[3]-1,r[3],r[3]+1,3,7) for r in s]
        rec = h.bind(s, api, core)
        self.assertEqual(h.frontier(rec[0], 102),"in_poll")
        self.assertEqual(h.frontier(rec[1], 205),"in_receive")
        self.assertEqual(h.frontier(rec[1], 209),"in_decode")
        self.assertEqual(h.frontier(rec[1], 214),"after_decode")
        self.assertEqual(h.gap(rec,core)["intervals_ns"]["poll"],[3,1])
        with self.assertRaises(ValueError):
            h.bind(s,api[::-1],core)
        with self.assertRaises(ValueError):
            h.bind(s,api[:-1],core)

    def test_no_extra_arrival(self):
        with patch.object(gaps286.h,"summarize",return_value=[dict(taken=31)]):
            trace=[dict(step=1,end=1,arrivals=[0]*32),dict(step=2,end=1000,arrivals=[])]
            arm=[(b"",0,0,i,0,i,i,i) for i in range(32)]
            with self.assertRaises(ValueError):
                gaps286.summarize(arm,arm,trace)


if __name__ == "__main__":
    unittest.main()
