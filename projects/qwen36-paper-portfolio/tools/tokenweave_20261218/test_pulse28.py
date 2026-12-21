"""Synthetic event clocks and exact BF16 checks. No target-device speed claims."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import torch

import pulse28 as s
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

    def test_gate0_before_third_collective(self):
        self.assertEqual(self.cfg["variants"]["C"],s.j.plan(None)[0]["variant_sha256"]["C"])
        for a,b in s.o.PAIRS:
            self.assertEqual(sum(r.index(a)<r.index(b) for r in self.cfg["order"][2:]),6)
        for key,label in (("C","E"),("D","F")):
            args,cpu=self.prep(7184)
            t,dist,d,stream,norm,layout=args
            flow=s.flows_for(layout)[0][key]
            ff,_=s.o.replay.preload(t,dist,d,stream,norm,flow,layout)
            timer=s.o.Timeline(t,d,layout["pieces"],stream,1)
            out=timer.wrap(flow.compute)(t,*ff)
            tl=timer.finish()[0]
            s.validate(tl,label)
            self.assertEqual(s.o.runner.failed(t,s.o.replay.logical(t,flow,ff,out),d,s.o.FIELDS),[])
            self.assertEqual([n for k,q,n in cpu.calls if k=="ar"],layout["pieces"]*2)
            for op in ("wo","wup","wd","wq"):
                self.assertEqual([n for k,q,n in cpu.calls if k==op],layout["pieces"])
            dispatch=[k for k,q,n in cpu.calls if k in ("ar","wup","wd")]
            if label=="F":
                self.assertEqual(dispatch[:5],["ar","ar","wup","ar","wd"])
                self.assertGreaterEqual(tl["comm"][2][0],tl["main"][0][1])
            else:
                self.assertEqual(dispatch[:5],["ar","ar","ar","wup","wd"])
        with self.assertRaises(RuntimeError):
            s.validate(tl,"D")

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
        out=self.stack.parent/"pulse28-owner"/"results"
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
        self.assertFalse(report["q64_measured"] or report["model_claim"] or
                         report["eligible_for_holdout"])
        for frame in report["frames"]:
            self.assertEqual(set(frame["pairs"]),{"D_vs_C","F_vs_E","E_vs_C","F_vs_D"})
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
        # Delay the entire main sequence and AR2s equally. This preserves
        # operation durations and genuine dependencies, except GateUp0 -> AR1.2.
        v["F"]["timeline"]=deepcopy(v["F"]["timeline"])
        point=v["F"]["timeline"][0]
        shift=point["comm"][2][0]-point["main"][0][1]+0.1
        for times in point["main"]+point["comm"][3:]:
            times[:]=[x+shift for x in times]
        s.o.validate(point,"E")
        with self.assertRaisesRegex(RuntimeError,"GateUp0"):
            verify()


if __name__=="__main__":
    unittest.main()
