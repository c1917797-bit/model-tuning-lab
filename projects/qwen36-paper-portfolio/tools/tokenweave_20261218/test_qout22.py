"""Offline BF16 and evidence tests. No serving, real frames or NPU needed."""
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import alt_deploy
import alt22_deploy
import lean_depth
import lean_variant
import qout22 as probe
from test_weave import CPU, Event, check_bits, inputs
import tri21_deploy


class Qout(unittest.TestCase):
    def setUp(self):
        for p in (patch.dict(os.environ),patch.dict(sys.modules)):
            p.start()
            self.addCleanup(p.stop)
        os.environ.pop("Q38_TW_RESTORE",None)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        depth,alt,tri,self.dest = [self.root/n for n in ("tw19depth6","alt","tri","tw22alt")]
        files = lean_depth.render(probe.HERE,probe.HERE/"tw_lean.py",6,6)
        lean_variant.materialize(depth,files,True)
        alt_deploy.deploy(depth,alt,True)
        tri21_deploy.deploy(alt,tri,True)
        alt22_deploy.deploy(tri,self.dest,True)
        os.environ["Q38_VARIANT"] = str(depth)
        ctrl,_,_ = probe.base.deployed(depth)
        sys.modules["tw_stream"] = ctrl
        target = patch.object(probe.base,"control",ctrl,create=True)
        target.start()
        self.addCleanup(target.stop)
        self.control = ctrl
        self.programs,self.hashes = probe.variants()

    def test_hashes_order_and_controller(self):
        raw = (self.dest/"tw_lean.py").read_bytes()
        self.assertEqual(self.hashes["alt22"],probe.CORE)
        self.assertEqual(probe.render(raw,"alt22"),raw)
        with self.assertRaises(RuntimeError):
            probe.render(raw+b" ","direct")
        stub = dict(pin="previous",sources={n:probe.sha(probe.HERE/n)
                                    for n in ("depth_replay.py","depth_owner.sh")})
        with patch.object(probe.base,"plan",return_value=(stub,[])):
            plan,_ = probe.plan(self.root)
        self.assertEqual(plan["compute_sha256"],self.hashes)
        self.assertEqual(set(plan["sources"]),{"qout22.py","qout22.sh","depth_replay.py","depth_owner.sh"})
        self.assertEqual(Counter(map(tuple,plan["timed_order"])),Counter({p:2 for p in probe.ORDERS}))
        self.assertEqual(plan.pop("pin"),probe.identity(plan))
        (self.dest/"tw_live.py").write_bytes(b"drift")
        with self.assertRaisesRegex(RuntimeError,"drift"):
            probe.variants()

    def test_real_row_counts_reduced_width_and_no_q_copy(self):
        original_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,original_threads)
        torch.set_num_threads(1)
        for _,layer,n in probe.runner.FRAMES:
            d = inputs(n,8 if layer%2 else 6)
            cpu = CPU(d)
            t = cpu.torch
            t.bfloat16,t.empty = torch.bfloat16,torch.empty
            expected = self.control.compute(t,d,cpu.ar,cpu.norm)
            k = probe.cut(n)
            idx,inv = order = self.programs["alt22"]["indices"](torch,"cpu",n,k)
            parts = tuple(d["res"].index_select(0,sel) for sel in (idx[:k],idx[k:2*k],idx[2*k:]))
            for arm,scope in self.programs.items():
                logs,ptrs,joins = [],[],[]
                def mm(x,w,*,out):
                    self.assertIs(cpu.active,cpu.main)
                    self.assertEqual(w.data_ptr(),d["wq"].data_ptr())
                    ptrs.append(out.data_ptr())
                    return torch.mm(x,w,out=out)
                def cat(xs):
                    joins.append(xs[0].size(1))
                    return torch.cat(xs)
                t.mm,t.cat = mm,cat
                cpu.calls.clear()
                src = scope["ResidualPieces"](parts,cpu.comm,order,k)
                args = dict(d,packed_in=True,packed_out=True,res=src,_qout_addresses=logs)
                got = scope["compute"](t,args,cpu.ar,cpu.norm,order,k,cpu.comm)
                self.assertEqual(joins,[4] if arm=="direct" else [4,len(d["wq"])])
                if arm=="alt22":
                    self.assertEqual((logs,ptrs),([],[]))
                else:
                    probe.addresses(logs*probe.BURST,arm,n,len(d["wq"]))
                    self.assertEqual(ptrs,[rec[5] for rec in logs])
                self.assertEqual([m for name,_,m in cpu.calls if name=="ar"],[k,k,n-2*k]*2)
                logical = scope["logical_residual"](t,got["res2"],cpu.comm,order,k)
                check_bits(self,dict(got,res2=logical),expected)

    def simulate(self, fault=None):
        d = inputs(80,8)
        cpu = CPU(d)
        t = cpu.torch
        for key in ("long","tensor","int32","int16","bfloat16","isfinite","stack","empty"):
            setattr(t,key,getattr(torch,key))
        d.update(self.control.compute(t,d,cpu.ar,cpu.norm))
        cpu.synchronize = cpu.reset_peak_memory_stats = lambda:None
        cpu.memory_allocated = lambda:100
        cpu.max_memory_allocated = lambda:400
        active = False
        votes,collectives = [],[]
        self.attempts = []
        def ar(x):
            if x.dtype==torch.int32:
                self.assertFalse(active)
                votes.append(int(x.item()))
                x.mul_(4)
            else:
                self.assertTrue(active)
                collectives.append(len(x))
                x.mul_(2)
        def mm(x,w,*,out):
            self.assertTrue(active)
            self.attempts.append(out.data_ptr())
            if fault=="unsupported":
                raise NotImplementedError("unsupported operation")
            z = torch.mm(x,w,out=out)
            if fault=="wrong_address":
                return z.clone()
            if fault=="bit" and out.storage_offset()>0:
                z.view(torch.int16)[0,0] ^= 1
            return z
        t.mm = mm
        dist = SimpleNamespace(all_reduce=ar,barrier=lambda:None)
        inner = probe.base.burst
        def burst(t,call,depth,retain):
            nonlocal active
            active = True
            collectives.clear()
            saved,elapsed = inner(t,call,depth,retain)
            active = False
            self.assertEqual(collectives,[24,24,32]*2*probe.BURST)
            return saved,elapsed
        with patch.object(Event,"synchronize",lambda self:None,create=True), \
             patch.object(Event,"elapsed_time",lambda self,other:other.time-self.time,create=True), \
             patch.object(probe.base,"burst",burst):
            row = probe.test_frame(t,dist,d,cpu.comm,cpu.norm)
        if fault is None:
            self.assertEqual(votes,[1]*(3*(1+probe.N)))
        return row

    def test_no_retry_or_downgrade(self):
        for cause,expected in (("unsupported","required torch.mm"),("wrong_address","changed destination")):
            with self.assertRaisesRegex(RuntimeError,expected):
                self.simulate(cause)
            self.assertEqual(len(self.attempts),1)
        failed = self.simulate("bit")
        self.assertEqual(failed["samples"],[])
        self.assertEqual(failed["trace"]["direct"]["failed"],[["q"]]*probe.BURST)

    def test_independent_rank_audit(self):
        row = self.simulate()
        row.update(step=17,layer=3,rows=80)
        workers = [deepcopy(row) for _ in range(4)]
        for rank,w in enumerate(workers):
            for i,sample in enumerate(w["samples"]):
                for j,arm in enumerate(probe.ARMS):
                    values = sample["values"][arm]
                    values.update(burst_ms=1000 if i<probe.WARM else 60+6*rank-6*j,
                                  wall_ms=1000 if i<probe.WARM else 90-6*rank-3*j,peak=420+rank-5*j)
        owner = self.root/"owner"
        out = owner/"results"
        out.mkdir(parents=True)
        (owner/"exit_code").write_text("0")
        cfg = {"compute_sha256":self.hashes}
        def emit(rank,w):
            (out/f"rank-{rank}.json").write_text(json.dumps(
                dict(rank=rank,physical=rank+2,config=cfg,frames=[w])))
        for rank,w in enumerate(workers):
            emit(rank,w)
        with patch.object(probe,"plan",return_value=(cfg,[])), \
             patch.object(probe.runner.tw_inputs,"private"), \
             patch.object(probe.runner,"FRAMES",[(17,3,80)]), \
             patch.object(probe.runner.tw_inputs,"shapes",return_value={"q":[80,8]}):
            audit = probe.audit(self.root,out)
            self.assertEqual(audit["exact_output_checks"],720)
            self.assertEqual(audit["address_checks"],144)
            info = audit["frames"][0]
            self.assertNotIn("addresses",info)
            self.assertEqual(info["arms"]["alt22"]["median_ms"],13)
            self.assertEqual(info["arms"]["direct"]["median_wall_ms"],14)
            perf = info["comparisons"]["direct_vs_alt22"]
            self.assertEqual((perf["wins"],perf["wall_wins"]),(12,12))
            self.assertEqual(perf["paired_ms_saved"],2)
            self.assertEqual(perf["paired_wall_ms_saved"],1)
            self.assertEqual(perf["peak_bytes_saved"],10)
            self.assertEqual(perf["saved_reference_first_ms"],2)
            self.assertEqual(perf["saved_candidate_first_ms"],2)
            for fault in ("pointer","separate","stride","missing","timing","bit","order","weight"):
                w = deepcopy(workers[3])
                last = w["samples"][-1]
                if fault=="pointer":
                    w["addresses"]["direct"][0][6] += 2
                elif fault=="stride":
                    w["addresses"]["direct"][2][4] += 1
                elif fault=="separate":
                    a,b = w["addresses"]["separate"][:2]
                    b[3:] = a[3:]
                elif fault=="missing":
                    w["addresses"]["direct"].pop()
                elif fault=="timing":
                    last["values"]["direct"]["wall_ms"] = 0
                elif fault=="bit":
                    last["values"]["alt22"]["failed"] = [["norm2"]]
                elif fault=="order":
                    last["order"].reverse()
                else:
                    w["projection_width"] += 1
                emit(3,w)
                with self.subTest(fault=fault),self.assertRaises(RuntimeError):
                    probe.audit(self.root,out)


if __name__=="__main__":
    unittest.main()
