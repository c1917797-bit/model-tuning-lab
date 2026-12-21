"""Offline contracts for sweep27. CPU timings here are only synthetic."""
import copy
from collections import Counter
import json
import unittest
from unittest.mock import patch

import torch

import sweep27 as m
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

    def test_previous_protocol_and_frozen_scope(self):
        old=m.m.plan(None)[0]
        self.assertEqual(self.cfg["mix27_pin"],old["pin"])
        self.assertEqual(self.cfg["gate"],old["gate"])
        self.assertEqual(self.cfg["threshold_both_clocks_ms"],0.261)
        self.assertEqual(self.cfg["shift"],{"C":0,"F":-768,"G":-1152})
        for n in self.cfg["layouts"]:
            x=self.cfg["layouts"][n]
            self.assertEqual(x["C"],old["layouts"][n]["C"])
            self.assertEqual(x["G"]["pieces"][0],1536 if n=="7722" else 1152)
            self.assertEqual(x["G"]["pieces"][2],x["C"]["pieces"][2])
        with self.assertRaisesRegex(RuntimeError,"unknown"):
            m.describe(7184,2304,-1536)
        with patch.dict(m.FROZEN,{"mix27.py":"0"*64}):
            with self.assertRaisesRegex(RuntimeError,"drift"):
                m.plan(None)

    def test_selectors_and_controls(self):
        self.assertEqual(self.cfg["variants"]["C"],m.j.plan(None)[0]["variant_sha256"]["C"])
        self.assertEqual(len(set(self.cfg["variants"].values())),3)
        counts=Counter(map(tuple,self.cfg["order"][2:]))
        self.assertEqual(len(counts),6)
        self.assertEqual(set(counts.values()),{2})
        for _,_,n in m.FRAMES:
            base=m.xy.layout(self.flow,n)["A"]
            flows,_,cuts=m.programs(base)
            k=base["k"]
            for key,delta in zip(m.ARMS,(0,-768,-1152)):
                r=cuts[key]
                self.assertEqual(r["pieces"],[k+delta,k-delta,n-2*k])
                self.assertEqual(r["crossing_rows"],base["crossing_rows"])
                rows,inv=flows[key].permutations(n,k)
                self.assertEqual(rows[2*k:],self.flow.permutations(n,k)[0][2*k:])
                chunks=torch.tensor(rows).split(r["pieces"])
                restored=m.screen.scatter(torch,chunks,r["logical"])
                self.assertEqual(restored.tolist(),list(range(n)))
        with self.assertRaisesRegex(RuntimeError,"unknown"):
            m.describe(7184,2304,192)
        with patch.object(m.xy.tri_tree22,"signature",side_effect=[(1,1),(0,1)]):
            with self.assertRaisesRegex(RuntimeError,"K64"):
                m.certify(self.flow,base,rows,0)

    def test_actual_calls_and_stream_fences(self):
        args,cpu=self.prep(7184)
        t,dist,d,stream,norm=args
        flows,_,cuts,entries,_=m.bind(*args)
        for key in m.ARMS:
            cpu.calls.clear()
            out=flows[key].compute(t,*entries[key])
            expected=cuts[key]["pieces"]
            for op in ("wo","wup","wd","wq"):
                self.assertEqual([n for k,q,n in cpu.calls if k==op],expected)
            self.assertEqual([n for k,q,n in cpu.calls if k=="ar"],expected*2)
            self.assertEqual([len(x) for x in out["res2"].chunks],expected)
            self.assertFalse(m.m.runner.failed(t,m.m.replay.logical(t,flows[key],entries[key],out),d,m.m.FIELDS))
        with self.assertRaisesRegex(ValueError,"residual"):
            flows["G"].compute(t,*entries["F"])
        cpu.calls.clear()
        with patch.object(t.ops.npu,"npu_swiglu",side_effect=RuntimeError("test failure")):
            with self.assertRaisesRegex(RuntimeError,"test failure"):
                flows["F"].compute(t,*entries["F"])
        self.assertEqual(sum(name=="ar" for name,q,n in cpu.calls),3)
        self.assertEqual(cpu.main.clock,cpu.comm.clock)

    def test_numerical_rejection_stops_all_measurements(self):
        args,_=self.prep(7184)
        args[2]["up"].view(torch.int16)[0,1]^=1
        session=m.Session(None,0)
        session.frames=list(m.FRAMES)
        with patch.object(m.screen.base,"burst",side_effect=AssertionError):
            z=session.execute(*args)
        self.assertEqual(z["full"],{"C":["up"]})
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
        out=self.stack.parent/"mix27-owner"/"results"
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
            self.assertEqual(set(frame["pairs"]),{"F_vs_C","G_vs_C"})
        rows[0]["calls"]["G"][0][1]+=1
        with self.assertRaisesRegex(RuntimeError,"preflight"):
            verify()
        rows[0]["calls"]["G"][0][1]-=1
        data=rows[5]["samples"][3]
        data["order"]=m.sequence(2)
        with self.assertRaisesRegex(RuntimeError,"order"):
            verify()
        data["order"]=m.sequence(3)
        data["values"]["F"]["wall_ms"]=float("nan")
        with self.assertRaisesRegex(RuntimeError,"wall"):
            verify()

    def test_both_clocks_and_memory(self):
        times={"C":60,"F":58,"G":59}
        def sample(i):
            return dict(order=m.sequence(i),values={k:dict(burst_ms=v,wall_ms=v,peak=3,
                         base=5,failed=[[]]) for k,v in times.items()})
        w=dict(trace=sample(0)["values"],samples=[sample(i) for i in range(m.m.N)])
        rows=[copy.deepcopy(w) for _ in range(4)]
        self.assertTrue(m.j.worth(m.compare(rows,"C","F")))
        self.assertFalse(m.j.worth(m.compare(rows,"C","G")))
        rows[3]["samples"][3]["values"]["F"]["peak"]=4
        self.assertFalse(m.j.worth(m.compare(rows,"C","F")))
        rows[3]["samples"][3]["values"]["F"]["peak"]=3
        for obs in rows[3]["samples"]:
            obs["values"]["F"]["wall_ms"]=61
        self.assertFalse(m.j.worth(m.compare(rows,"C","F")))


if __name__=="__main__":
    unittest.main()
