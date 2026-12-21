"""Offline contracts for fold27. CPU timings here are only synthetic."""
import copy
from collections import Counter
import json
import unittest
from unittest.mock import patch

import torch

import fold27 as m
import test_hyper24 as fixture
import test_xy23 as layout_fixture


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        layout_fixture.Selection.setUpClass.__func__(cls)

    def setUp(self):
        layout_fixture.Selection.setUp(self)
        shapes=patch.object(m.g,"DIMS",{"gate_up":(8,4),"down":(4,4)})
        shapes.start()
        self.addCleanup(shapes.stop)
        self.cfg=m.plan(None)[0]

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
        return args[:-1],cpu

    def test_plan_and_scope(self):
        old=m.m.plan(None)[0]
        self.assertEqual(self.cfg["mix27_pin"],old["pin"])
        self.assertEqual(self.cfg["gate"],old["gate"])
        self.assertEqual(self.cfg["threshold_both_clocks_ms"],0.261)
        self.assertEqual(self.cfg["variants"]["C"],old["variants"]["C"])
        self.assertEqual(len(set(self.cfg["variants"].values())),3)
        counts=Counter(map(tuple,self.cfg["order"][2:]))
        self.assertEqual(len(counts),6)
        self.assertEqual(set(counts.values()),{2})
        for _,_,n in m.FRAMES:
            layouts=self.cfg["layouts"][str(n)]
            orig=old["layouts"][str(n)]["C"]
            self.assertEqual(layouts["C"],orig)
            for name,start in (("H",0),("I",1)):
                self.assertEqual(layouts[name],dict(orig,fold=start))
        with patch.dict(m.FROZEN,{"mix27.py":"0"*64}):
            with self.assertRaisesRegex(RuntimeError,"drift"):
                m.plan(None)
        with self.assertRaisesRegex(RuntimeError,"non-adjacent"):
            m.fold_source("",2)

    def test_actual_calls_and_stream_fences(self):
        for _,_,n in m.FRAMES:
            args,cpu=self.prep(n)
            t,dist,d,stream,norm=args
            flows,_,cuts,entries,_=m.bind(*args)
            k=2688 if n==7722 else 2304
            widths=[k,k,n-2*k]
            heights={"C":widths,"H":[2*k,n-2*k],"I":[k,n-k]}
            for key in m.ARMS:
                cpu.calls.clear()
                out=flows[key].compute(t,*entries[key])
                calls=[(op,height) for op,q,height in cpu.calls if q is cpu.main]
                for op in ("wo","act","wd","wq"):
                    self.assertEqual([x for name,x in calls if name==op],widths)
                self.assertEqual([x for name,x in calls if name=="wup"],heights[key])
                self.assertEqual([x for name,q,x in cpu.calls if name=="ar"],widths*2)
                self.assertEqual([x for name,q,x in cpu.calls if name=="norm"],widths*2)
                self.assertEqual([len(x) for x in out["res2"].chunks],widths)
                self.assertFalse(m.m.runner.failed(t,m.m.replay.logical(t,flows[key],entries[key],out),d,m.m.FIELDS))
                self.assertEqual(sum(name=="wait" for name,x in calls),6)
                events=[name for name,x in calls if name in {"wait","wup","wd"}]
                self.assertEqual(events[:5],{"C":["wait","wup","wd","wait","wup"],
                    "H":["wait","wait","wup","wd","wd"],"I":["wait","wup","wd","wait","wait"]}[key])

    def test_fold_exception_fences_and_no_retry(self):
        args,cpu=self.prep(7218)
        flows,_,_,entries,_=m.bind(*args)
        t=args[0]
        for key in ("H","I"):
            cpu.calls.clear()
            def fail(parts,*a,**kw):
                self.assertEqual(len(parts),2)
                raise RuntimeError("join failed")
            with patch.object(t,"cat",fail),self.assertRaisesRegex(RuntimeError,"join failed"):
                flows[key].compute(t,*entries[key])
            self.assertEqual(sum(name=="ar" for name,q,n in cpu.calls),3 if key=="H" else 4)
            self.assertEqual(cpu.main.clock,cpu.comm.clock)

    def test_folded_matmul_bit_drift_rejects_before_burst(self):
        for arm,height in (("H",4608),("I",4880)):
            args,cpu=self.prep(7184)
            def altered(x,w):
                y=cpu.linear(x,w)
                if len(x)==height and w is args[2]["wup"]:
                    y.view(torch.int16)[-1,2]^=1
                return y
            session=m.Session(None,0)
            session.frames=list(m.FRAMES)
            with patch.object(args[0].nn.functional,"linear",altered),patch.object(
                    m.screen.base,"burst",side_effect=AssertionError):
                z=session.execute(*args)
            self.assertEqual(z["full"]["C"],[])
            self.assertIn("up",z["full"][arm])
            self.assertNotIn("complete",z)
            self.assertEqual(session.passed,0)
            self.assertEqual(list(session),m.FRAMES)

    def test_receipt_and_tamper(self):
        session=m.Session(None,0)
        session.frames=list(m.FRAMES)
        rows=[]
        for i,(step,layer,n) in enumerate(session):
            args,_=self.prep(n)
            if i<4:
                with patch.object(m.screen.base,"burst",side_effect=AssertionError):
                    z=session.execute(*args)
            else:
                z=session.execute(*args)
            self.assertTrue(z["complete"])
            z.update(step=step,layer=layer,rows=n)
            rows.append(z)
        self.assertEqual(len(rows),8)
        out=self.stack.parent/"fold27-owner"/"results"
        out.mkdir(parents=True)
        (out.parent/"exit_code").write_text("0")
        def verify():
            for rank in range(4):
                doc=dict(rank=rank,physical=rank+2,config=self.cfg,frames=rows)
                (out/f"rank-{rank}.json").write_text(json.dumps(doc))
            with patch.object(m.m.runner.tw_inputs,"private"):
                return m.audit(None,out,self.cfg["pin"])
        report=verify()
        self.assertEqual(report["exact_chain_checks"],3408)
        self.assertFalse(report["q64_measured"] or report["model_claim"])
        self.assertFalse(any(report["eligible_for_holdout"].values()))
        for frame in report["frames"]:
            self.assertEqual(set(frame["pairs"]),{"H_vs_C","I_vs_C"})
        rows[0]["calls"]["I"][0][1]+=1
        with self.assertRaisesRegex(RuntimeError,"preflight"):
            verify()
        rows[0]["calls"]["I"][0][1]-=1
        data=rows[5]["samples"][3]
        data["order"]=m.sequence(2)
        with self.assertRaisesRegex(RuntimeError,"order"):
            verify()
        data["order"]=m.sequence(3)
        data["values"]["H"]["wall_ms"]=float("nan")
        with self.assertRaisesRegex(RuntimeError,"wall"):
            verify()

    def test_both_clocks_and_memory(self):
        times={"C":60,"H":58,"I":59}
        def sample(i):
            return dict(order=m.sequence(i),values={k:dict(burst_ms=v,wall_ms=v,peak=3,
                         base=5,failed=[[]]) for k,v in times.items()})
        w=dict(trace=sample(0)["values"],samples=[sample(i) for i in range(m.m.N)])
        rows=[copy.deepcopy(w) for _ in range(4)]
        self.assertTrue(m.j.worth(m.compare(rows,"C","H")))
        self.assertFalse(m.j.worth(m.compare(rows,"C","I")))
        rows[3]["samples"][3]["values"]["H"]["peak"]=4
        self.assertFalse(m.j.worth(m.compare(rows,"C","H")))
        rows[3]["samples"][3]["values"]["H"]["peak"]=3
        for obs in rows[3]["samples"]:
            obs["values"]["H"]["wall_ms"]=61
        self.assertFalse(m.j.worth(m.compare(rows,"C","H")))


if __name__=="__main__":
    unittest.main()
