"""Offline front28 contracts. CPU clocks and data are synthetic."""
from collections import Counter
import copy
import json
import unittest
from unittest.mock import patch

import torch

import front28 as f
import test_mix27 as parent
import test_xy23 as layout_fixture


def k64(rows):
    # Independent BF16-word zone map, including the tail of each rank extent.
    width=rows*1280
    stride=64*((width+191)//192)
    def zone(word):
        rank,local=divmod(word,width)
        return rank*3+local//stride
    for i in range(rows):
        start=i*5120
        left,right=zone(start),zone(start+5119)
        end=(left//3)*width+min(width,(1+left%3)*stride)
        yield left,right,end-start if left!=right else 5120


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        layout_fixture.Selection.setUpClass.__func__(cls)

    def setUp(self):
        layout_fixture.Selection.setUp(self)
        shapes=patch.object(f.m.g,"DIMS",{"gate_up":(8,4),"down":(4,4)})
        shapes.start()
        self.addCleanup(shapes.stop)
        self.cfg=f.plan(None)[0]

    prep=parent.Replay.prep

    def test_four_real_geometries(self):
        self.assertEqual(self.cfg["variants"]["C"],f.j.plan(None)[0]["variant_sha256"]["C"])
        self.assertEqual(len(set(self.cfg["variants"].values())),3)
        counts=Counter(map(tuple,self.cfg["order"][2:]))
        self.assertEqual(len(counts),6)
        self.assertEqual(set(counts.values()),{2})
        for n,k,cross in ((7184,2304,8),(7200,2304,0),(7722,2688,6),(7218,2304,6)):
            base=f.xy.layout(self.flow,n)["A"]
            flows,pins,cuts=f.programs(base)
            self.assertEqual((pins,cuts),(self.cfg["variants"],self.cfg["layouts"][str(n)]))
            whole=list(k64(n))
            for key,first,second in (("C",k,k),("J",1152,2688),("K",1152,3072)):
                cut=cuts[key]
                sizes=[first,second,n-first-second]
                self.assertEqual(cut["pieces"],sizes)
                self.assertEqual(cut["k"],(first+second)//2)
                rows,inv=flows[key].permutations(n,cut["k"])
                self.assertEqual([rows[i] for i in inv],list(range(n)))
                self.assertEqual(cut["order_sha256"],f.identity([rows,inv]))
                self.assertEqual([whole[i] for i in rows],[cell for size in sizes for cell in k64(size)])
                crossings=[p for p,i in enumerate(rows) if whole[i][0]!=whole[i][1]]
                self.assertEqual(len(crossings),cross)
                self.assertTrue(all(i>=first+second for i in crossings))
                pieces=torch.tensor(rows).split(sizes)
                self.assertEqual(f.screen.scatter(torch,pieces,cut["logical"]).tolist(),list(range(n)))
        with self.assertRaises(RuntimeError):
            f.describe(7184,1920,-384)
        with self.assertRaises(ValueError):
            flows["J"].permutations(n,cuts["K"]["k"])

    def test_actual_six_collectives_and_packed_edge(self):
        args,cpu=self.prep(7184)
        t,dist,d,stream,norm=args
        flows,_,cuts,entries,_=f.bind(*args)
        for key in f.ARMS:
            cpu.calls.clear()
            out=flows[key].compute(t,*entries[key])
            sizes=cuts[key]["pieces"]
            self.assertEqual([len(x) for x in out["res2"].chunks],sizes)
            actual=[[op,n] for op,q,n in cpu.calls if op in ("wo","wup","wd","ar","wq")]
            self.assertEqual(actual,f.m.schedule(cuts[key]))
            self.assertEqual([n for op,q,n in cpu.calls if op=="ar" and q is cpu.comm],sizes*2)
            logical=f.m.replay.logical(t,flows[key],entries[key],out)
            self.assertEqual(f.m.runner.failed(t,logical,d,f.m.FIELDS),[])
        with self.assertRaisesRegex(ValueError,"residual"):
            flows["K"].compute(t,*entries["J"])
        cpu.calls.clear()
        with patch.object(t.ops.npu,"npu_swiglu",side_effect=RuntimeError("test failure")):
            with self.assertRaisesRegex(RuntimeError,"test failure"):
                flows["J"].compute(t,*entries["J"])
        self.assertEqual(sum(op=="ar" for op,q,n in cpu.calls),3)
        self.assertEqual(cpu.main.clock,cpu.comm.clock)

    def test_third_arm_gate_bit_failure_prevents_all_timing(self):
        args,_=self.prep(7184)
        t,_,d,_,_=args
        original=t.nn.functional.linear
        def flip(x,w):
            y=original(x,w)
            if w is d["wup"] and len(x)==3072:
                y.view(torch.int16)[0,1]^=1
            return y
        session=f.Session(None,0)
        session.frames=list(f.FRAMES)
        with patch.object(t.nn.functional,"linear",side_effect=flip), \
                patch.object(f.screen.base,"burst",side_effect=AssertionError):
            z=session.execute(*args)
        self.assertNotIn("complete",z)
        self.assertEqual(z["full"]["C"],[])
        self.assertEqual(z["full"]["J"],[])
        self.assertIn("up",z["full"]["K"])
        self.assertEqual(session.passed,0)
        self.assertEqual(list(session),f.FRAMES)

    def test_four_rank_receipts_and_tamper(self):
        session=f.Session(None,0)
        session.frames=list(f.FRAMES)
        rows=[]
        for i,(step,layer,n) in enumerate(session):
            args,_=self.prep(n)
            if i<4:
                with patch.object(f.screen.base,"burst",side_effect=AssertionError):
                    z=session.execute(*args)
            else:
                z=session.execute(*args)
            self.assertTrue(z["complete"])
            z.update(step=step,layer=layer,rows=n)
            rows.append(z)
        self.assertEqual(len(rows),8)
        out=self.stack.parent/"front28-owner"/"results"
        out.mkdir(parents=True)
        (out.parent/"exit_code").write_text("0")
        def verify():
            for rank in range(4):
                doc=dict(rank=rank,physical=rank+2,config=self.cfg,frames=rows)
                (out/f"rank-{rank}.json").write_text(json.dumps(doc))
            with patch.object(f.m.runner.tw_inputs,"private"):
                return f.audit(None,out,self.cfg["pin"])
        report=verify()
        self.assertEqual(report["exact_chain_checks"],3408)
        self.assertEqual(report["preflight_bf16_checks"],4*4*3*11)
        self.assertFalse(report["q64_measured"] or report["model_claim"])
        self.assertEqual(report["eligible_for_holdout"],{"J":False,"K":False})
        for frame in report["frames"]:
            self.assertEqual(set(frame["pairs"]),{"J_vs_C","K_vs_C"})
        rows[0]["calls"]["J"][0][1]+=1
        with self.assertRaisesRegex(RuntimeError,"preflight"):
            verify()
        rows[0]["calls"]["J"][0][1]-=1
        data=rows[5]["samples"][3]
        data["order"]=f.sequence(2)
        with self.assertRaisesRegex(RuntimeError,"order"):
            verify()
        data["order"]=f.sequence(3)
        data["values"]["K"]["failed"]=[["q"]]
        with self.assertRaisesRegex(RuntimeError,"burst"):
            verify()
        data["values"]["K"]["failed"]=[[]]
        data["values"]["J"]["wall_ms"]=float("nan")
        with self.assertRaisesRegex(RuntimeError,"wall"):
            verify()

    def test_worst_rank_dual_clocks_and_peak(self):
        def sample(i):
            return dict(order=f.sequence(i),values={k:dict(burst_ms=v,wall_ms=v,peak=3,
                        base=5,failed=[[]]) for k,v in (("C",60),("J",58),("K",59))})
        w=dict(trace=sample(0)["values"],samples=[sample(i) for i in range(f.m.N)])
        rows=[copy.deepcopy(w) for _ in range(4)]
        self.assertTrue(f.j.worth(f.compare(rows,"C","J")))
        self.assertFalse(f.j.worth(f.compare(rows,"C","K")))
        for key,v in (("peak",4),("burst_ms",61),("wall_ms",61)):
            bad=copy.deepcopy(rows)
            for x in bad[3]["samples"]:
                x["values"]["J"][key]=v
            self.assertFalse(f.j.worth(f.compare(bad,"C","J")))


if __name__=="__main__":
    unittest.main()
