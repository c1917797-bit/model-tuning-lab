"""Synthetic CPU event and binding checks. No device performance claims."""
from collections import Counter
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import hyper24 as h
import test_xy23 as fixture
from test_weave import CPU, Event, Queue, inputs


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Selection.setUpClass.__func__(cls)

    def setUp(self):
        fixture.Selection.setUp(self)
        self.cfg = h.plan(None)[0]

    def test_schedule_and_gate(self):
        self.assertEqual(self.cfg["arms"],["A","C","B"])
        self.assertEqual(set(self.cfg["layouts"]),{str(g[2]) for g in h.FRAMES})
        self.assertTrue(all(c==2 for c in Counter(tuple(x) for x in self.cfg["order"][2:]).values()))
        self.assertEqual(len(set(tuple(x) for x in self.cfg["order"][2:])),6)
        for k in (2304,2688,None):
            cfg = self.cfg
            session = h.Session(None,0)
            session.frames = list(h.FRAMES)
            self.assertEqual(list(session),h.FRAMES)
            visited = []
            for g in session:
                visited.append(g)
                if len(session.windows)<4:
                    cut = cfg["layouts"][str(g[2])]["k"]
                    session.windows.append([1000000]*2+[261000 if cut==k else 260999]*12)
            self.assertEqual(visited,h.FRAMES*(1 if k is None else 2))
        with self.assertRaisesRegex(RuntimeError,"invalid window"):
            h.budget([[1]*14]*3+[[1]*13+[0]])

    def prepare(self,n):
        d = inputs(n)
        cpu = CPU(d)
        t = cpu.torch
        for key in ("long","tensor","int32","int16","bfloat16","isfinite","stack"):
            setattr(t,key,getattr(torch,key))
        d.update(self.f.control.compute(t,d,cpu.ar,cpu.norm,trace=True))
        cpu.calls.clear()
        vec = Queue(cpu)
        cpu.Stream = lambda:vec
        cpu.synchronize = cpu.reset_peak_memory_stats = lambda:None
        cpu.memory_allocated = lambda:100
        cpu.max_memory_allocated = lambda:400
        def reduce(x,op=None):
            if op=="MAX":
                self.assertEqual(x.shape,(14,))
            else:
                x.mul_(4 if x.dtype==torch.int32 else 2)
        dist = SimpleNamespace(all_reduce=reduce,barrier=lambda:None,ReduceOp=SimpleNamespace(MAX="MAX"))
        for p in (patch.object(Event,"synchronize",lambda self:None,create=True),
                  patch.object(Event,"elapsed_time",lambda self,e:e.time-self.time,create=True)):
            p.start()
            self.addCleanup(p.stop)
        args = t,dist,d,cpu.comm,cpu.norm,self.cfg["layouts"][str(n)]
        return args,cpu,vec

    def test_full_frame_and_stream_order(self):
        args,cpu,vec = self.prepare(7184)
        head = h.screen(*args)
        self.assertEqual(head["worst_ns"],[3000000]*14)
        cpu.calls.clear()
        rec = h.measure(*args)
        self.assertTrue(rec["complete"])
        self.assertEqual(rec["full"],{a:[] for a in h.ARMS})
        self.assertEqual([r["order"] for r in rec["samples"]],self.cfg["order"])
        calls = [(k,q,n) for k,q,n in cpu.calls if k in ("wup","wd","act")]
        def one(which):
            return [(k,q,n) for k,q,n in calls[which*9:which*9+9]]
        self.assertEqual([k for k,q,n in one(0)],["wup","act","wd"]*3)
        self.assertEqual([k for k,q,n in one(1)],["wup","wup","act","wd","wup","act","wd","act","wd"])
        self.assertEqual([k for k,q,n in one(2)],["wup","act","wup","act","wd","wup","act","wd","wd"])
        self.assertTrue(all(q is (vec if k=="act" else cpu.main) for k,q,n in one(2)))
        self.assertEqual([n for k,q,n in one(2) if k=="wd"],[2304,2304,2576])
        self.assertEqual(len(vec.waits),6*(1+6*15))
        self.assertEqual(len(calls),9*3*(1+6*15))

    def test_wrong_intermediate_blocks_before_burst(self):
        args,_,_ = self.prepare(7722)
        args[2]["act"].view(torch.int16)[0,1] ^= 1
        with patch.object(h.base,"burst",side_effect=AssertionError):
            rec = h.measure(*args)
        self.assertNotIn("complete",rec)
        self.assertEqual(rec["full"],{"A":["act"]})

    def test_exception_fences_and_no_retry(self):
        args,cpu,vec = self.prepare(7218)
        f,_ = h.transformed(self.flow)
        t,dist,d,stream,norm,layout = args
        invoke_args,_ = h.preload(t,dist,d,stream,norm,f,layout)
        def fail(x):
            self.assertIs(cpu.active,vec)
            vec.clock += 15
            raise RuntimeError("partial activation")
        t.ops.npu.npu_swiglu = fail
        with self.assertRaisesRegex(RuntimeError,"partial activation"):
            f.compute(t,*invoke_args,vector=vec)
        self.assertEqual(sum(name=="wup" for name,_,_ in cpu.calls),1)
        self.assertEqual(len(vec.waits),2)
        self.assertGreaterEqual(cpu.main.clock,vec.clock)
        self.assertEqual(cpu.main.clock,cpu.comm.clock)

    def mock_record(self,geom,rank,active):
        step,layer,n = geom
        common = dict(step=step,layer=layer,rows=n,layout=self.cfg["layouts"][str(n)],complete=True)
        ns = 90000 if active and rank==3 and n==7722 else 30000
        probe = dict(common,phase="budget",trace={},samples=[dict(ns=[ns]*3,failed=[]) for _ in range(14)],
                     worst_ns=[270000 if active and n==7722 else 90000]*14)
        def data(hold):
            return {a:dict(wall_ms=m+4,burst_ms=m,base=12,peak=60,failed=[[] for _ in range(6 if hold else 1)])
                    for a,m in zip(h.ARMS,(70,80,60))}
        arm = dict(common,phase="compare",compute_sha256=h.xy.LEAN,ffn_sha256=self.cfg["ffn_sha256"],
                   full={a:[] for a in h.ARMS},trace=data(True),
                   samples=[dict(order=h.sequence(i),values=data(False)) for i in range(14)])
        return probe,arm

    def test_end_to_end_audit(self):
        folder = self.stack.parent/"hyper24-owner"
        out = folder/"results"
        out.mkdir(parents=True,mode=0o700)
        (folder/"exit_code").write_text("0")
        def verify():
            for i,rec in enumerate(records):
                (out/f"rank-{i}.json").write_text(json.dumps(rec))
            with patch.object(h.runner.tw_inputs,"private"):
                return h.audit(None,out,self.cfg["pin"])
        for active in (False,True):
            records = []
            for rank in range(4):
                first,last = zip(*(self.mock_record(g,rank,active) for g in h.FRAMES))
                frames = first+last if active else first
                records.append(dict(rank=rank,physical=rank+2,config=self.cfg,frames=list(frames)))
            report = verify()
            self.assertEqual(report["exact_output_checks"],4080 if active else 672)
            self.assertEqual(report["budget"]["run_pairs"],active)
            self.assertFalse(report["model_claim"])
            self.assertEqual("pairs" in report["frames"][0],active)
        self.assertTrue(all(x["candidate_for_holdout"] for x in report["frames"]))
        self.assertFalse(report["frames"][0]["pairs"]["C_vs_A"]["promising"])
        rec = records[0]["frames"][-1]
        rec["samples"][-1]["values"]["B"]["peak"] += 1
        self.assertFalse(verify()["frames"][-1]["candidate_for_holdout"])
        rec["samples"][3]["values"]["C"]["failed"] = [["q"]]
        with self.assertRaisesRegex(RuntimeError,"invalid burst"):
            verify()
        rec["samples"][3]["values"]["C"]["failed"] = [[]]
        rec["samples"][2]["order"] = h.sequence(3)
        with self.assertRaisesRegex(RuntimeError,"arm order"):
            verify()
        rec["samples"][2]["order"] = h.sequence(2)
        records[1]["frames"][0]["worst_ns"][5] += 1
        with self.assertRaisesRegex(RuntimeError,"budget conflict"):
            verify()


if __name__=="__main__":
    unittest.main()
