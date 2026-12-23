"""Synthetic CPU fixtures for S89. No experimental outputs or device access."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import order89 as s
from test_issue59 import HERE, LIB, point, worker


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = s.encode(obj)
    path.write_bytes(data)
    return sha256(data).hexdigest()


def make43(d):
    audit = d/"tw43-check.ZkyfGGwb"/"audit.json"
    audit.parent.mkdir(parents=True)
    (audit.parent/"sensitivity43.py").write_bytes((HERE/"sensitivity43.py").read_bytes())
    owner = d.parent/s.q.OWNER
    cfg = dict(stage="contention43",pin=s.q.PLAN,ar_pieces=6,
               same_weights=True,instrumented={"E":"C","F":"D"})
    frames = [{}]*4 + [worker(g) for g in s.q.FRAMES]
    pins = [write(owner/"results"/f"rank-{i}.json",
                  dict(rank=i,physical=i+2,config=cfg,frames=frames)) for i in range(4)]
    (owner/"exit_code").write_text("0")
    pin = write(audit, dict(config=cfg,ranks_sha256=pins,exact_chain_checks=4544,
                            stored_output_substitution=False))
    with patch.object(s.q, "AUDIT", pin):
        ref = s.q.run(owner,audit)
    return pin, write(d/"tw59-issue.n0hOiBrk"/"issue.json",ref)


def make61(d):
    owner = d.parent/"tw61-s1.rbb35DLy"
    check = d/"tw61-issue.Qm1FXqza"
    (check/"relay61").mkdir(parents=True)
    (check/"relay61"/"exit").write_text("2")
    (check/"tw61-s1-exit").write_text("2")
    frames, reported = [{}]*4, []
    for _,_,n in s.q.FRAMES:
        samples = [dict(order="CZ" if i%2 == 0 else "ZC",
                        values=dict(C=dict(burst_ms=110.,wall_ms=112.),
                                    Z=dict(burst_ms=109.25,wall_ms=111.4))) for i in range(14)]
        frames.append(dict(samples=samples))
        pair = dict(wall=dict(wins=12,paired_ms_saved=.1),device=dict(wins=12,paired_ms_saved=.125))
        reported.append(dict(rows=n,pairs=dict(Z_vs_C=pair)))
    pins = [write(owner/"results"/f"rank-{i}.json",dict(rank=i,physical=i+2,frames=frames))
            for i in range(4)]
    (owner/"exit_code").write_text("0")
    return write(check/"tw61-s1-audit.json",dict(config=dict(stage="issue61"),
                 comparison="goz_issue61_vs_goz",passed_frames=0,exact_chain_checks=2272,
                 ranks_sha256=pins,frames=reported))


class Order89(unittest.TestCase):
    def test_graphs_preserve_branches_and_streams(self):
        self.assertEqual(len(set(s.ALL)),42)
        self.assertEqual(list(s.GRAPHS[s.C].items()),list(s.q.OLD.items()))
        self.assertEqual(list(s.GRAPHS[s.S61].items()),list(s.q.NEW.items()))
        for g in s.GRAPHS.values():
            self.assertEqual([i for k,i in g if k == "ar"],list(range(6)))
            self.assertEqual([i for k,i in g if k == "act"],list(range(3)))
            for i in range(3):
                self.assertEqual(g["act",i],[("gate",i)])
                self.assertIn(("ar",i),g["gate",i])
                self.assertIn(("act",i),g["down",i])
                self.assertIn(("ar",i+3),g["q",i])
                self.assertEqual(g["ar",i+3],[("down",i),("ar",i+2)])
        for bad in ("DGGDGDQQQ", "GQDDGGDDQ", "GGGDQQQDD", "GGGDDDQQ"):
            with self.assertRaisesRegex(ValueError,"illegal"):
                s.graph(bad)

    def test_unchanged_control_and_s59_fixed(self):
        for comm in (.2,.9,2.2,4.):
            e, f = point(False,1.,comm),point(True,.6,comm)
            call = s.prepare(LIB,e,f)
            for op in (False,True):
                self.assertEqual(s.replay(call,s.GRAPHS[s.C],op),(0.,[0.]*3))
            self.assertAlmostEqual(s.replay(call,s.q.NEW,False)[0],
                                   s.q.evaluate(LIB,e,f)["conservative"])
            for graph in s.GRAPHS.values():
                fixed,_ = s.replay(call,graph,False)
                best,credits = s.replay(call,graph,True)
                self.assertGreaterEqual(best-fixed,-s.TOL)
                self.assertLessEqual(best-fixed,sum(credits)+s.TOL)
                self.assertTrue(all(0 <= g <= min(exposure,cap)
                                    for g,(exposure,cap) in zip(credits,call[2])))

    def test_union_is_clipped_and_only_lost_exposure_counts(self):
        self.assertAlmostEqual(s.union(1.,5.,[(2.,3.5),(0.,2.5),(4.,6.)]),3.5)
        self.assertEqual(s.union(1.,1.4,[(1.4,5.)]),0.)
        # E Gate1 costs 1.0, with SUM 0.25 and AddNorm 0.25. Only SUM can count.
        for fcost,cap in ((.5,.25),(.9,.1),(1.2,0.)):
            c = s.prepare(LIB,point(),point(True,fcost))
            best,gates = s.replay(c,s.q.NEW,True)
            self.assertAlmostEqual(best,cap)
            self.assertAlmostEqual(gates[1],cap)
            self.assertEqual(gates[0],0.)
        # Shift the old exposure to another SUM even though E-F remains positive.
        c = s.prepare(LIB,point(),point(True,.5))
        c[2][1] = (.05, .5)
        self.assertEqual(s.replay(c,s.q.OLD,True)[1][1],0.)

    def test_each_gate_has_its_own_cap(self):
        c = s.prepare(LIB,point(),point(True,.4))
        best,gates = s.replay(c,s.GRAPHS["GGGDDDQQQ"],True)
        self.assertEqual(gates,[0.,.25,.25])
        self.assertAlmostEqual(best,.5)
        self.assertEqual(s.replay(c,s.GRAPHS["GGGDDDQQQ"],False),(0.,[0.]*3))

    def test_slowest_rank_reselection_and_rejection(self):
        self.assertAlmostEqual(s.slowest([101.,100.,99.,97.],[3.,0.,3.,1.]),1./6)
        self.assertAlmostEqual(s.slowest([101.,100.,99.,97.],[3.,-4.,3.,1.]),-.5)
        for gains in ((3.,4.,5.),(1.,2.,3.,float("nan")),(1.,2.,3.,97.)):
            with self.assertRaises(ValueError):
                s.slowest([101.,100.,99.,97.],gains)
        rows = [worker(s.q.FRAMES[1]) for _ in range(4)]
        rows[0]["samples"][12]["order"] = "DCEF"
        with self.assertRaisesRegex(ValueError,"order drift"):
            s.batches(LIB,rows)
        with self.assertRaisesRegex(ValueError,"coverage"):
            s.batches(LIB,rows[:3])

    def test_full_four_frame_replay_and_evidence_binding(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)/"evidence"
            a43,r59 = make43(d)
            r61 = make61(d)
            with patch.object(s.q,"AUDIT",a43),patch.object(s,"REPORT59",r59),patch.object(s,"REPORT61",r61):
                result = s.run(d)
                self.assertEqual(result["order_count"],42)
                self.assertEqual(result["timed_rank_calls_per_order"],1152)
                self.assertEqual(result["C"]["frames_clearing_proxy"],dict(fixed=0,optimistic=0))
                self.assertNotIn(result["best_other"]["order"],(s.C,s.S61))
                self.assertEqual(result["best_other"]["frames_clearing_proxy"]["optimistic"],4)
                self.assertFalse(any(result[k] for k in ("formal","peak_gate_proven","model_claim",
                                 "numerical_gate_passed","eligible_for_holdout","q64_measured")))
                for item in result["S61"]["frames"]:
                    self.assertAlmostEqual(item["S59_optimistic_ms"]["device"],.4)
                    self.assertAlmostEqual(item["S61_measured_ms"]["device"],.125)
                    self.assertAlmostEqual(item["optimistic"]["device"]["median_ms"],.25)
                    self.assertFalse(item["optimistic"]["clears_time_proxy"])
                fail = d/"tw61-issue.Qm1FXqza"/"tw61-s1-exit"
                fail.write_text("0")
                with self.assertRaisesRegex(ValueError,"S61 exit"):
                    s.observed(d,LIB)
                fail.write_text("2")
                (d.parent/"tw61-s1.rbb35DLy"/"results"/"rank-0.json").write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError,"digest"):
                    s.observed(d,LIB)
                (d.parent/s.q.OWNER/"results"/"rank-2.json").write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError,"digest"):
                    s.run(d)


if __name__ == "__main__":
    unittest.main()
