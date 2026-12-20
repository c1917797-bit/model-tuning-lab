"""Offline contracts for XY-Serve-inspired selection. Timings are synthetic."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import paper21_tests as fixtures
import stack22
from test_weave import CPU, Event, inputs
import tri21_deploy
import xy23 as xy


class Selection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        f=fixtures.TestReplay()
        cls.addClassCleanup(f.doCleanups)
        f.setUp()
        cls.f=f
        root=f.path.parent
        cls.stack=root/"tw22stack"
        tri21_deploy.deploy(f.path,root/"tw21tl",True)
        stack22.deploy(root/"tw21tl",cls.stack,True)
        cls.flow=xy.deployed()

    def setUp(self):
        stub=patch.object(xy.base,"plan",return_value=({"pin":"previous","sources":{}},[]))
        stub.start()
        self.addCleanup(stub.stop)

    def test_exact_layout_pin_and_crossings(self):
        plan,_=xy.plan(None)
        self.assertEqual(plan.pop("pin"),xy.identity(plan))
        self.assertEqual(plan["compute_sha256"],stack22.alt.CANDIDATE)
        self.assertFalse(plan["model_claim"])
        self.assertEqual(plan["order"],[["A","B"],["B","A"]]*7)
        for (_,_,n),k,c in zip(xy.FRAMES,(2304,2304,2688,2304),(8,0,6,6)):
            cuts=plan["layouts"][str(n)]
            for a,x in (("A",k),("B",k+384)):
                r=cuts[a]
                self.assertEqual(r["pieces"],[x,x,n-2*x])
                self.assertEqual((r["rows_examined"],r["mismatches"],r["crossing_rows"]),(n,0,c))
            self.assertNotEqual(cuts["A"]["order_sha256"],cuts["B"]["order_sha256"])

    def test_isolated_owner_imports_original_capture_stream(self):
        work=self.stack.parent/"xy23"
        capture=self.stack.parent/"tw35"
        work.mkdir()
        capture.mkdir()
        for name in (*xy.SOURCES,"xy23.py","xy23_owner.sh"):
            shutil.copy(xy.HERE/name,work/name)
        for name in ("tw_capture.py","tw_inputs.py","tw_frames.py","audit_tw.py"):
            shutil.copy(xy.HERE/name,capture/name)
        env=dict(os.environ,Q38_TW_LIB=str(capture),Q38_FFN_LIB=str(xy.base.FFN))
        code="""import xy23 as xy
from unittest.mock import patch
assert xy.runner.tw_stream is xy.tri_tree22.tw_stream is xy.base.control
with patch.object(xy.base,'reference_plan',return_value=({'plan_sha':xy.base.CAPTURE,'sources':{}},[])):
    cfg,frames=xy.plan(None)
print(cfg['sources']['xy23.py'])
"""
        output=subprocess.check_output([sys.executable,"-B","-c",code],cwd=work,env=env)
        self.assertEqual(output.decode().strip(),xy.sha(Path(xy.__file__)))

    def test_reject_code_or_partition_drift(self):
        path=self.stack/"tw_lean.py"
        data=path.read_bytes()
        try:
            path.write_bytes(data+b"\n")
            with self.assertRaisesRegex(RuntimeError,"drift"):
                xy.plan(None)
        finally:
            path.write_bytes(data)
        with patch.object(xy.tri_tree22,"compare",return_value=(1,8)):
            with self.assertRaisesRegex(RuntimeError,"K64"):
                xy.layout(self.flow,7184)
        with self.assertRaisesRegex(RuntimeError,"unprofiled"):
            xy.layout(self.flow,7168)

    def run_mock(self,corrupt=False):
        n=7184
        d=inputs(n)
        cpu=CPU(d)
        t=cpu.torch
        for key in ("long","tensor","int32","int16","bfloat16","isfinite","stack"):
            setattr(t,key,getattr(torch,key))
        d.update(self.f.control.compute(t,d,cpu.ar,cpu.norm))
        if corrupt:
            d["q"].view(torch.int16)[0,0]^=1
        cpu.synchronize=cpu.reset_peak_memory_stats=lambda:None
        cpu.memory_allocated=lambda:100
        cpu.max_memory_allocated=lambda:400
        active=False
        loads,collectives,joins,votes,visits=[],[],[],[],[]
        def ar(x):
            if x.dtype==torch.int32:
                self.assertFalse(active)
                votes.append(int(x.item()))
                x.mul_(4)
            else:
                self.assertTrue(active)
                collectives.append(len(x))
                x.mul_(2)
        def select(x,dim,ids):
            if x is d["res"]:
                self.assertFalse(active)
                self.assertIs(cpu.active,cpu.comm)
                loads.append(len(ids))
            return torch.index_select(x,dim,ids)
        def cat(chunks):
            if active:
                joins.append(len(chunks))
            return torch.cat(chunks)
        t.index_select,t.cat=select,cat
        dist=SimpleNamespace(all_reduce=ar,barrier=lambda:None)
        original=xy.base.burst
        def burst(t,call,depth,retain):
            nonlocal active
            active=True
            joins.clear()
            collectives.clear()
            saved,elapsed=original(t,call,depth,retain)
            active=False
            self.assertEqual(depth,2)
            self.assertEqual(len(saved),6 if retain else 1)
            k=saved[0]["res2"].cut
            visits.append(k)
            for out in saved:
                edge=out["res2"]
                self.assertIs(edge.stream,cpu.comm)
                self.assertEqual([len(x) for x in edge.chunks],[k,k,n-2*k])
            self.assertEqual(collectives,[k,k,n-2*k]*12)
            self.assertEqual(joins,[3]*12)
            return saved,elapsed
        with patch.object(Event,"synchronize",lambda self:None,create=True), \
             patch.object(Event,"elapsed_time",lambda self,e:e.time-self.time,create=True), \
             patch.object(xy.base,"burst",burst):
            row=xy.test_frame(t,dist,d,cpu.comm,cpu.norm)
        self.assertEqual(loads,[2304,2304,2576,2688,2688,1808])
        if corrupt:
            self.assertEqual(votes,[0])
            self.assertEqual(row["trace"]["A"]["failed"],[["q"]]*6)
            self.assertNotIn("complete",row)
        else:
            self.assertTrue(row["complete"])
            self.assertEqual(votes,[1]*30)
            self.assertEqual(visits,[2304,2688]+[2304,2688,2688,2304]*7)

    def test_six_call_handoff_and_order(self):
        self.run_mock()

    def test_lsb_failure_stops_before_timing(self):
        self.run_mock(corrupt=True)

    def mock_workers(self,geom,cuts):
        def sample(a,rank,retain):
            ms=(60 if a=="A" else 48) if rank==3 else 36
            return dict(burst_ms=ms,wall_ms=ms+6,peak=900 if retain else 300,
                        base=1000,failed=[[] for _ in range(6 if retain else 1)])
        def values(r,retain):
            return {a:sample(a,r,retain) for a in xy.ARMS}
        return [dict(step=geom[0],layer=geom[1],rows=geom[2],layout=deepcopy(cuts),
                     compute_sha256=xy.LEAN,complete=True,trace=values(r,True),
                     samples=[dict(order=xy.sequence(i),values=values(r,False)) for i in range(xy.N)])
                for r in range(4)]

    def test_clock_peak_and_order_are_separate_gates(self):
        g=xy.FRAMES[1]
        cuts=xy.layout(self.flow,g[2])
        for kind in ("clean","wall","peak","order","tie"):
            workers=self.mock_workers(g,cuts)
            for i,s in enumerate(workers[3]["samples"][2:]):
                b=s["values"]["B"]
                if kind=="wall":
                    b["wall_ms"]=67
                if kind=="peak":
                    b["peak"]=301
                if kind=="order" and i%2:
                    b["burst_ms"]=62
                if kind=="tie" and i<6:
                    b["burst_ms"]=60
            summary=xy.summarize(g,workers,cuts)
            self.assertEqual(summary["candidate_for_holdout"],kind=="clean")
            self.assertEqual(summary["device"]["median_ms"]["A"],10)
            self.assertEqual(summary["regular_peak_bytes"]["A"],300)
            self.assertEqual(summary["retained_peak_bytes"]["B"],900)
        # 8/12 wins and positive overall, but a negative BA median.
        gate=xy.compare([[10]*12,[8,11,8,11,8,11,8,11,8,9,8,9]])
        self.assertEqual(gate["wins"],8)
        self.assertFalse(gate["promising"])

    def test_fail_closed_summary(self):
        geom=xy.FRAMES[0]
        cuts=xy.layout(self.flow,geom[2])
        for kind in ("timing","order","missing","fields","cut","trace"):
            workers=self.mock_workers(geom,cuts)
            w=workers[0]
            row=w["samples"][2]
            if kind=="timing":
                row["values"]["A"]["wall_ms"]=float("nan")
            if kind=="order":
                row["order"].reverse()
            if kind=="missing":
                w["samples"].pop()
            if kind=="fields":
                row["values"]["B"]["failed"]=[["res2"]]
            if kind=="cut":
                w["layout"]["B"]["k"]-=384
            if kind=="trace":
                w["trace"]["A"]["failed"].pop()
            with self.assertRaises(RuntimeError):
                xy.summarize(geom,workers,cuts)

    def test_offline_audit_rechecks_plan_and_reports_no_model_or_holdout(self):
        folder=self.stack.parent/"owner"
        out=folder/"results"
        out.mkdir(parents=True,mode=0o700)
        (folder/"exit_code").write_text("0")
        cfg,_=xy.plan(None)
        frames=[self.mock_workers(g,cfg["layouts"][str(g[2])]) for g in xy.FRAMES]
        # One slower frame cannot be hidden behind the other three.
        for rec in frames[2][3]["samples"]:
            rec["values"]["B"]["burst_ms"]=75
        for rank in range(4):
            doc=dict(config=cfg,rank=rank,physical=rank+2,frames=[w[rank] for w in frames])
            (out/f"rank-{rank}.json").write_text(json.dumps(doc))
        with patch.object(xy.runner.tw_inputs,"private"):
            with self.assertRaisesRegex(RuntimeError,"plan changed"):
                xy.audit(None,out,"wrong")
            result=xy.audit(None,out,cfg["pin"])
        self.assertFalse(result["holdout_complete"] or result["model_claim"] or result["online_policy_changed"])
        self.assertEqual(result["exact_output_checks"],1920)
        self.assertEqual([f["candidate_for_holdout"] for f in result["frames"]],[True,True,False,True])


if __name__=="__main__":
    unittest.main()
