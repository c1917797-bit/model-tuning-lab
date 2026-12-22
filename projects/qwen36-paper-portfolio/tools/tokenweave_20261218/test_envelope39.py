"""Synthetic dependency and donor checks. No device or model access."""
import unittest

import envelope39 as e
import test_cycle32 as fixture


class Envelope(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Cycle.setUpClass()
        cls.ms = fixture.Cycle.row["ms"]
        cls.clock = staticmethod(e.p.b.c.cycle32.summarize)

    def group(self, records, n=7184, index=8):
        measured = [self.clock(ms) for ms in records]
        whole = [m["whole"] for m in measured]
        slow = max(range(4), key=whole.__getitem__)
        sample = dict(eligible=index, n=n, slow_rank=slow, slow_rank_ms=measured[slow],
                      rank_whole_ms=whole)
        return sample, records

    def test_strata(self):
        def key(tier="Q32", rank=2, n=7184, ms=None, layer=4, op="q", j=0, case="same_shape"):
            return e.bucket(tier,rank,n,ms or self.ms,(layer,op,j),case)
        self.assertEqual(key(),key(layer=5,j=1))
        self.assertNotEqual(key(case="same_piece"),key(case="same_piece",j=1))
        for other in (key(layer=2),key(layer=3),key(j=2),key(op="o"),key(rank=1),
                      key(tier="Q64"),key(n=7200)):
            self.assertNotEqual(key(),other)
        self.assertNotEqual(key(op="ar1"),key(op="ar2"))
        with self.assertRaisesRegex(ValueError,"row count"):
            key(n=7183)
        # A change in the preceding layer's guarded path must split the pool.
        fs = dict(self.ms)
        del fs["3/vtc.start"],fs["3/vtc.end"]
        self.assertNotEqual(key(ms=fs),key())

    def test_piece_relaxation_and_slowest_rank_switch(self):
        fast_piece = dict(self.ms)
        fast_piece["2/q.1.end"] -= 1
        others = [{k:v*.999 for k,v in self.ms.items()}]*3
        group = self.group([fast_piece]+others)
        row, = e.evaluate("Q32",[group],self.clock)
        self.assertEqual(row["same_piece"]["joint"]["saved_ms"],0)
        self.assertEqual(row["same_shape"]["joint"]["critical_physical"],3)
        self.assertAlmostEqual(row["same_shape"]["joint"]["saved_ms"],self.ms["done"]*.001)
        self.assertEqual(row["same_shape"]["shortened"],1)
        self.assertEqual(row["same_shape"]["communication"]["saved_ms"],0)
        self.assertEqual(row["same_shape"]["q"],row["same_shape"]["joint"])
        for role in ("o","mlp"):
            self.assertEqual(row["same_shape"][role]["saved_ms"],0)

    def test_never_borrow_from_different_total_rows(self):
        donor = dict(self.ms)
        donor["2/q.0.end"] -= 1
        a = self.group([self.ms]*4)
        for n, saving in ((7184,1),(7200,0)):
            b = self.group([donor]*4,n,24)
            rows = e.evaluate("Q32",[a,b],self.clock)
            self.assertEqual(rows[0]["same_piece"]["joint"]["saved_ms"],saving)
            self.assertEqual(rows[1]["same_piece"]["joint"]["saved_ms"],0)

    def test_wait_is_a_join_and_residual_is_preserved(self):
        ms = dict(self.ms)
        ms["2/ar2.2.end"] = 37
        ms["2/wait.5.end"] = 37.5
        ms["2/q.2.start"] = 38
        self.clock(ms)
        saved = lambda cuts: ms["done"] - e.replay(ms,cuts)
        self.assertEqual(saved({(2,"ar1",0):1}),0)
        self.assertEqual(saved({(2,"ar2",2):3}),1)
        self.assertEqual(saved({(2,"q",1):2}),0)
        self.assertEqual(saved({(2,"q",1):2,(2,"ar2",2):3}),3)
        with self.assertRaisesRegex(ValueError,"service reduction"):
            saved({(2,"q",2):2})

    def test_inventory_and_q64_guard(self):
        ms = dict(self.ms)
        del ms["4/vtc.start"],ms["4/vtc.end"]
        clock = e.p.b.z.readers()[1]
        metric = clock(ms)
        s = dict(n=7184,eligible=8,slow_rank=0,slow_rank_ms=metric,rank_whole_ms=[ms["done"]]*4)
        row, = e.evaluate("Q64",[(s,[ms]*4)],clock)
        self.assertEqual(row["same_shape"]["joint"]["saved_ms"],0)
        with self.assertRaisesRegex(ValueError,"four clocks"):
            e.evaluate("Q64",[(s,[ms]*3)],clock)
        with self.assertRaisesRegex(ValueError,"critical rank"):
            e.evaluate("Q64",[(dict(s,slow_rank=2),[ms]*4)],clock)
        del ms["5/ar2.0.end"]
        with self.assertRaisesRegex(RuntimeError,"missing"):
            e.evaluate("Q64",[(s,[ms]*4)],clock)


if __name__ == "__main__":
    unittest.main()
