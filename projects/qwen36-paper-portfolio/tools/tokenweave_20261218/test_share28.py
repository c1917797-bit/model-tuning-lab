"""Synthetic event clocks and exact BF16 checks. No target-device speed claims."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import torch

import share28 as s
import test_overlap26 as parent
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

    prep=parent.Replay.prep

    def test_only_one_extra_dependency(self):
        self.assertEqual(self.cfg["variants"]["C"],s.j.plan(None)[0]["variant_sha256"]["C"])
        for a,b in s.o.PAIRS:
            self.assertEqual(sum(r.index(a)<r.index(b) for r in self.cfg["order"][2:]),6)
        for key,label,wait in (("C","E",0),("D","F",9)):
            args,cpu=self.prep(7184)
            t,dist,d,stream,norm,layout=args
            flow=s.flows_for(layout)[0][key]
            ff,_=s.replay.preload(t,dist,d,stream,norm,flow,layout)
            timer=s.Timeline(t,d,layout["pieces"],stream,1)
            out=timer.wrap(flow.compute)(t,*ff)
            tl=timer.finish()[0]
            s.validate(tl,label)
            self.assertEqual(s.o.runner.failed(t,s.replay.logical(t,flow,ff,out),d,s.o.FIELDS),[])
            self.assertEqual([n for k,q,n in cpu.calls if k=="ar"],layout["pieces"]*2)
            for op in ("wo","wup","wd","wq"):
                self.assertEqual([n for k,q,n in cpu.calls if k==op],layout["pieces"])
            self.assertEqual(len(tl["waits"]),6+(label=="F"))
            stats=s.durations(tl)
            self.assertEqual(stats["main_wait"],wait)
            self.assertEqual(stats["extra_wait"],wait)
            self.assertEqual(stats["gate_ar.0"],3 if label=="E" else 0)
            self.assertEqual(stats["gate_up.0"],3)
            self.assertEqual(stats["down.0"],3)
            if label=="F":
                self.assertGreaterEqual(tl["main"][0][0],tl["comm"][2][2])
            with self.assertRaisesRegex(RuntimeError,"wait count"):
                s.validate(tl,"F" if label=="E" else "E")

    def test_all_frames_and_paired_reader(self):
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
        out=self.stack.parent/"share28-owner"/"results"
        out.mkdir(parents=True)
        (out.parent/"exit_code").write_text("0")
        def verify():
            for rank in range(4):
                doc=dict(rank=rank,physical=rank+2,config=self.cfg,frames=rows)
                (out/f"rank-{rank}.json").write_text(json.dumps(doc))
            with patch.object(s.o.runner.tw_inputs,"private"):
                return s.audit(None,out,self.cfg["pin"])
        report=verify()
        self.assertEqual(report["exact_chain_checks"],4544)
        self.assertEqual(report["measured_wait_intervals"],14976)
        self.assertFalse(report["q64_measured"] or report["model_claim"] or
                         report["eligible_for_holdout"])
        for frame in report["frames"]:
            self.assertEqual(set(frame["pairs"]),{"D_vs_C","F_vs_E","E_vs_C","F_vs_D"})
            stats=frame["paired_events_ms"]
            self.assertEqual(stats["pooled"]["main_wait"]["paired_saved"],-9)
            self.assertEqual(stats["pooled"]["gate_ar.0"]["paired_saved"],3)
            self.assertEqual(stats["pooled"]["gate_up.0"]["paired_saved"],0)
            self.assertEqual(stats["pooled"]["down.0"]["paired_saved"],0)
            self.assertEqual(stats["per_rank"],[stats["pooled"]]*4)
            self.assertLess(frame["pairs"]["D_vs_C"]["device"]["paired_ms_saved"],0)
            self.assertEqual(frame["pairs"]["D_vs_C"]["peak_bytes_saved"],0)
        rows[0]["full"]["F"]=["up"]
        with self.assertRaisesRegex(RuntimeError,"preflight"):
            verify()
        rows[0]["full"]["F"]=[]
        sample=rows[5]["samples"][3]
        sample["order"]=s.o.order(2)
        with self.assertRaisesRegex(RuntimeError,"order"):
            verify()
        sample["order"]=s.o.order(3)
        v=sample["values"]
        v["F"]["timeline"]=deepcopy(v["E"]["timeline"])
        with self.assertRaisesRegex(RuntimeError,"wait count"):
            verify()

    def test_detect_misordered_waits(self):
        args,_=self.prep(7184)
        tl=s.measure(*args[:-1])["samples"][2]["values"]["F"]["timeline"][0]
        for j in (0,-1):
            bad=deepcopy(tl)
            bad["waits"][j][0]=float("nan")
            with self.assertRaisesRegex(RuntimeError,"wait order"):
                s.validate(bad,"F")
        tl["waits"][1][1]=tl["waits"][1][0]
        with self.assertRaisesRegex(RuntimeError,"before completion"):
            s.validate(tl,"F")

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
        self.assertEqual(sum(op=="ar" for op,q,n in cpu.calls),3)
        self.assertEqual(cpu.main.clock,cpu.comm.clock)


if __name__=="__main__":
    unittest.main()
