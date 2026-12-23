"""Synthetic S120 checks, never inference results."""
from pathlib import Path
import tempfile
import unittest

import merge120 as m
from test_sensitivity43 import case, timeline, worker


class Merge(unittest.TestCase):
    def test_signature(self):
        for n,k in ((7184,2304),(7200,2304),(7722,2688),(7218,2304)):
            result = m.geometry(n,[k,k,n-2*k])
            self.assertEqual(result["rows"],n-k)
            self.assertEqual(result["mismatches"],0)
        with self.assertRaisesRegex(ValueError,"pieces"):
            m.geometry(7184,[2304]*3)

    def test_identity_gaps_and_moving_wait(self):
        e = timeline()
        f = timeline(True,.5)
        e["done"] += .9
        e["comm"][3] = [v+.25 for v in e["comm"][3]]
        p = m.prepare(e,f)
        self.assertAlmostEqual(m.project(p,merge=False)[0],0.)
        self.assertAlmostEqual(m.project(p)[0],0.)
        self.assertAlmostEqual(m.project(p,gate=True)[0],.5)
        # 0.25 measured gap + 0.5 combined HCCL + 0.25 first Norm.
        # After 3 ms of MLP1, a 5 ms tax exposes 3 ms of wait at Gate2.
        saved, waits = m.project(p,True,5.)
        self.assertAlmostEqual(waits["gate2"],3.)
        self.assertAlmostEqual(waits["q0"],0.)
        self.assertAlmostEqual(saved,-2.5)

    def test_norm_preserved_and_monotone(self):
        p = m.prepare(timeline(),timeline(True,1.5))
        self.assertEqual(p[2],0.)
        self.assertAlmostEqual(m.project(p,True,-50.)[0],m.project(p,True,-.5)[0])
        shifts = [m.project(p,True,extra)[0] for extra in (-1.,0.,1.,2.,3.,5.)]
        self.assertEqual(shifts,sorted(shifts,reverse=True))
        # A long second Norm cannot delay Gate2, but Q0 must wait for it.
        altered = (*p[:-1],7.)
        saved, waits = m.project(altered,True,-.5)
        self.assertAlmostEqual(waits["gate2"],0.)
        self.assertAlmostEqual(waits["q0"],1.25)
        self.assertLess(saved,0.)

    def test_peak_rank_reselected_per_clock_and_group(self):
        group = [worker(7200) for _ in range(4)]
        for i,r in enumerate(group):
            v = case(.5 if i<3 else 1.,.5,.3 if i<3 else 0.)
            if i==3:
                v["E"]["wall_ms"] += 6*.2
            for sample in r["samples"]:
                sample["values"] = v
        result = m.estimate(m.prepare_frame(group),True,0.)
        clocks = result["clocks"]
        self.assertAlmostEqual(clocks["burst_ms"]["median_ms"],.3)
        self.assertAlmostEqual(clocks["wall_ms"]["median_ms"],.1)
        self.assertEqual(result["delta_wait_ms"]["gate2"]["count"],288)
        self.assertTrue(clocks["burst_ms"]["passes"])
        self.assertFalse(result["passes"])

    def test_limit_and_order(self):
        records = [worker(7200) for _ in range(4)]
        for r in records:
            for s in r["samples"]:
                s["values"] = case(.5)
        result = m.analyze_frame(records,dict(rows=7200,pieces=[2304,2304,2592]))
        self.assertFalse(result["models"]["merge_only"]["passes"])
        self.assertTrue(result["models"]["gate0_tax100us"]["passes"])
        b = result["gate0_extra_limit"]
        self.assertAlmostEqual(b["passing_ms"],2.25+.5-m.SCREEN,delta=.0005)
        self.assertLessEqual(b["failing_ms"]-b["passing_ms"],.0005)
        self.assertFalse(m.screen([-.1,.5,.5,.5]*3)["passes"])
        records[0]["samples"][2]["order"] = "DECF"
        with self.assertRaisesRegex(ValueError,"order"):
            m.prepare_frame(records)

    def test_bad_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,"owner"):
                m.run(Path(d)/"D")
        e = timeline()
        e["comm"][2][1] = 0.
        with self.assertRaises(ValueError):
            m.prepare(e,timeline(True))
        with self.assertRaisesRegex(ValueError,"delta"):
            m.project(m.prepare(timeline(),timeline(True)),extra=float("nan"))


if __name__=="__main__":
    unittest.main()
