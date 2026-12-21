"""CPU dependency and accounting checks. No target-device measurements."""
import copy
import json
import unittest
from unittest.mock import patch

import torch

import overlap26 as s
import test_hyper24 as fixture
import test_xy23 as layout_fixture


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        layout_fixture.Selection.setUpClass.__func__(cls)

    def setUp(self):
        layout_fixture.Selection.setUp(self)
        shapes=patch.object(s.g,"DIMS",{"gate_up":(8,4),"down":(4,4)})
        shapes.start()
        self.addCleanup(shapes.stop)
        self.cfg=s.plan(None)[0]

    def prep(self,n):
        args,cpu,_=fixture.Replay.prepare(self,n)
        def reduce(x):
            if x.dtype==torch.int32:
                x.mul_(4)
            else:
                self.assertIs(cpu.active,cpu.comm)
                cpu.op("ar",x,4)
                x.mul_(2)
        args[1].all_reduce=reduce
        return args,cpu

    def test_exact_schedule_and_selective_overlap(self):
        self.assertEqual(self.cfg["variants"]["C"],s.j.plan(None)[0]["variant_sha256"]["C"])
        for a,b in s.PAIRS:
            self.assertEqual(sum(r.index(a)<r.index(b) for r in self.cfg["order"][2:]),6)
        for key in ("C","D"):
            args,cpu=self.prep(7184)
            t,dist,d,stream,norm,layout=args
            flow=s.flows_for(layout)[0][key]
            ff,_=s.replay.preload(t,dist,d,stream,norm,flow,layout)
            timer=s.Timeline(t,d,layout["pieces"],stream,1)
            out=timer.wrap(flow.compute)(t,*ff)
            tl=timer.finish()[0]
            s.validate(tl,"E" if key=="C" else "F")
            self.assertEqual(s.runner.failed(t,s.replay.logical(t,flow,ff,out),d,s.FIELDS),[])
            self.assertEqual([n for op,q,n in cpu.calls if op=="ar"],layout["pieces"]*2)
            self.assertEqual([n for op,q,n in cpu.calls if op=="wd"],layout["pieces"])
            got=s.intersection(tl["comm"][2][:2],tl["main"][2])
            self.assertEqual(got,3 if key=="C" else 0)
            if key=="C":
                with self.assertRaisesRegex(RuntimeError,"early"):
                    s.validate(tl,"F")
            else:
                self.assertGreaterEqual(tl["comm"][2][0],tl["main"][2][1])

    def test_paired_coverage_and_tamper(self):
        session=s.Session(None,0)
        session.frames=list(s.FRAMES)
        rows=[]
        for i,(step,layer,n) in enumerate(session):
            args,_=self.prep(n)
            if i<4:
                with patch.object(s.screen.base,"burst",side_effect=AssertionError):
                    z=session.execute(*args[:-1])
            else:
                z=session.execute(*args[:-1])
            self.assertTrue(z["complete"])
            z.update(step=step,layer=layer,rows=n)
            rows.append(z)
        self.assertEqual(len(rows),8)
        out=self.stack.parent/"overlap26-owner"/"results"
        out.mkdir(parents=True)
        (out.parent/"exit_code").write_text("0")
        def verify():
            for rank in range(4):
                doc=dict(rank=rank,physical=rank+2,config=self.cfg,frames=rows)
                (out/f"rank-{rank}.json").write_text(json.dumps(doc))
            with patch.object(s.runner.tw_inputs,"private"):
                return s.audit(None,out,self.cfg["pin"])
        report=verify()
        self.assertEqual(report["exact_chain_checks"],4544)
        self.assertFalse(report["q64_measured"] or report["model_claim"])
        for frame in report["frames"]:
            self.assertEqual(set(frame["pairs"]),{"D_vs_C","F_vs_E","E_vs_C","F_vs_D"})
            for name,count in (("E",288),("F",0)):
                self.assertEqual(frame["observed"][name]["event_overlap"]["ar1.2_down.0"]["positive_count"],count)
            self.assertEqual(frame["first_vs_second"]["down"]["piece0_saved_ms"],0)
        rows[0]["full"]["F"]=["act"]
        with self.assertRaisesRegex(RuntimeError,"preflight"):
            verify()
        rows[0]["full"]["F"]=[]
        sample=rows[5]["samples"][3]
        sample["order"]=s.order(2)
        with self.assertRaisesRegex(RuntimeError,"order"):
            verify()
        sample["order"]=s.order(3)
        v=sample["values"]
        v["F"]["timeline"]=copy.deepcopy(v["E"]["timeline"])
        with self.assertRaisesRegex(RuntimeError,"early"):
            verify()

    def test_fail_closed_and_fence(self):
        args,cpu=self.prep(7184)
        args[2]["up"].view(torch.int16)[0,1]^=1
        session=s.Session(None,0)
        session.frames=list(s.FRAMES)
        with patch.object(s.screen.base,"burst",side_effect=AssertionError):
            z=session.execute(*args[:-1])
        self.assertEqual(z["full"],{"C":["up"]})
        self.assertNotIn("complete",z)
        self.assertEqual(session.passed,0)
        self.assertEqual(list(session),s.FRAMES)
        t,dist,d,stream,norm,layout=args
        cpu.calls.clear()
        flow=s.flows_for(layout)[0]["D"]
        ff,_=s.replay.preload(t,dist,d,stream,norm,flow,layout)
        with patch.object(t.ops.npu,"npu_swiglu",side_effect=RuntimeError("test failure")):
            with self.assertRaisesRegex(RuntimeError,"test failure"):
                flow.compute(t,*ff)
        self.assertEqual(sum(op=="ar" for op,q,n in cpu.calls),2)
        self.assertEqual(cpu.main.clock,cpu.comm.clock)

    def test_gap_cannot_substitute_for_speed(self):
        e=dict(ops=[5,1,6,3,1,4,3,1,4])
        f=dict(ops=[5,1,5,6,1,5,3,1,4])
        v=s.contrast([e]*4,[f]*4)
        self.assertTrue(v["gate_up"]["median_gap_nonpositive_after"])
        self.assertFalse(v["gate_up"]["piece0_improved"])
        self.assertEqual(v["gate_up"]["piece1_saved_ms"],-3)
        self.assertTrue(v["down"]["piece0_improved"])


if __name__=="__main__":
    unittest.main()
