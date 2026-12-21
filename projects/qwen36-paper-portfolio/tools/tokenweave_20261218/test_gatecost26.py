"""Event accounting contracts and synthetic CPU checks for gatecost26."""
import json
import unittest
from unittest.mock import patch
import torch

import gatecost26 as g
import test_hyper24 as fixture
import test_xy23 as layout_fixture


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        layout_fixture.Selection.setUpClass.__func__(cls)

    def setUp(self):
        layout_fixture.Selection.setUp(self)
        shapes=patch.object(g,"DIMS",{"gate_up":(8,4),"down":(4,4)})
        shapes.start()
        self.addCleanup(shapes.stop)
        self.cfg=g.plan(None)[0]

    def test_exact_paired_schedule_and_audit(self):
        session=g.Session(None,0)
        session.frames=list(g.FRAMES)
        rows=[]
        for i,(step,layer,n) in enumerate(session):
            args,_,_=fixture.Replay.prepare(self,n)
            if i<4:
                with patch.object(g.screen.base,"burst",side_effect=AssertionError):
                    z=session.execute(*args[:-1])
            else:
                z=session.execute(*args[:-1])
            self.assertTrue(z["complete"])
            z.update(step=step,layer=layer,rows=n)
            rows.append(z)
        self.assertEqual(len(rows),8)
        out=self.stack.parent/"gatecost-owner"/"results"
        out.mkdir(parents=True)
        (out.parent/"exit_code").write_text("0")
        def verify():
            for rank in range(4):
                doc=dict(rank=rank,physical=rank+2,config=self.cfg,frames=rows)
                (out/f"rank-{rank}.json").write_text(json.dumps(doc))
            with patch.object(g.runner.tw_inputs,"private"):
                return g.audit(None,out,self.cfg["pin"])
        report=verify()
        self.assertEqual(report["exact_chain_checks"],2272)
        self.assertEqual(report["measured_inner_pairs"],10368)
        self.assertFalse(report["q64_measured"] or report["model_claim"])
        for x in report["frames"]:
            self.assertEqual(x["repetitions"],72)
            self.assertEqual(x["slowest_rank_ms"],dict(gate_up=9,down=9,swiglu=3,mlp=21,gemms=18))
            self.assertEqual(x["instrumentation"]["device"]["paired_overhead_ms"],0)
            self.assertEqual(sum(r["rows"] for r in x["pieces"]),x["rows"])
            for p in x["pieces"]:
                self.assertEqual(p["median_ms"],dict(gate_up=3,swiglu=1,down=3))
                self.assertAlmostEqual(p["effective_tflops"]["down"],2*p["rows"]*4*4/3e9)
        rows[0]["full"]["C"]=["act"]
        with self.assertRaisesRegex(RuntimeError,"preflight"):
            verify()
        rows[0]["full"]["C"]=[]
        sample=rows[5]["samples"][3]
        sample["order"]=g.order(2)
        with self.assertRaisesRegex(RuntimeError,"order"):
            verify()
        sample["order"]=g.order(3)
        v=sample["values"]["E"]["piece_ops_ms"][0]
        v[0]=10000
        with self.assertRaisesRegex(RuntimeError,"accounting"):
            verify()
        v[0]=float("nan")
        with self.assertRaisesRegex(RuntimeError,"coverage"):
            verify()
        v[0]=3
        sample["values"]["C"]["piece_ops_ms"]=[v]
        with self.assertRaisesRegex(RuntimeError,"coverage"):
            verify()

    def test_numerical_rejection(self):
        args,_,_=fixture.Replay.prepare(self,7184)
        args[2]["act"].view(torch.int16)[0,1]^=1
        session=g.Session(None,0)
        session.frames=list(g.FRAMES)
        with patch.object(g.screen.base,"burst",side_effect=AssertionError):
            z=session.execute(*args[:-1])
        self.assertEqual(z["full"],{"C":["act"]})
        self.assertNotIn("complete",z)
        self.assertEqual(session.passed,0)
        self.assertEqual(list(session),g.FRAMES)

    def test_slowest_rank_not_sum_of_maxima(self):
        a,b,c,d=[[1]*9 for _ in range(4)]
        a[0],b[1],c[2],d[4]=11,12,10,7
        r,hot=g.cost([[a,b,c,d],[d,c,a,b]])
        self.assertEqual(r["slowest_rank_ms"],dict(gate_up=13,swiglu=14,down=12,gemms=16,mlp=20))
        self.assertEqual(hot,[b,b])
        self.assertEqual(r["slowest_mlp_rank_counts"],{1:1,3:1})

    def test_required_speed_uses_net_time(self):
        self.assertIsNone(g.required(4.10)["Q32"]["full"]["required_speedup"])
        self.assertAlmostEqual(g.required(8.20)["Q32"]["full"]["required_speedup"],2.)
        self.assertAlmostEqual(g.required(1.328)["Q64_scenario_only"]["fifth"]["required_speedup"],2.)
        with self.assertRaisesRegex(RuntimeError,"invalid service"):
            g.required(float("nan"))


if __name__=="__main__":
    unittest.main()
