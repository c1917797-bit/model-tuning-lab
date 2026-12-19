"""Offline contract tests for the TASO Q rewrite. No performance inference."""
from copy import deepcopy
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import alt_deploy
import lean_depth
import lean_variant
import paper21_replay as probe
from test_weave import CPU, Event, check_bits, inputs


class TestReplay(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("Q38_TW_RESTORE",None)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.parent = Path(tmp.name)/"tw19depth6"
        self.path = self.parent.parent/"tw19altlive"
        files = lean_depth.render(probe.HERE,probe.HERE/"tw_lean.py",6,6)
        lean_variant.materialize(self.parent,files,True)
        doc = alt_deploy.deploy(self.parent,self.path,True)
        self.assertEqual(doc["manifest_sha256"],probe.ALT)
        os.environ["Q38_VARIANT"] = str(self.parent)
        control,_,_ = probe.base.deployed(self.parent)
        target = patch.object(probe.base,"control",control,create=True)
        target.start()
        self.addCleanup(target.stop)
        replacement = patch.dict(sys.modules,{"tw_stream":control})
        replacement.start()
        self.addCleanup(replacement.stop)
        self.control = control

    def test_pins(self):
        _,hashes = probe.variants()
        self.assertEqual(hashes["alt"],probe.flow.INPUT_SHA)
        self.assertNotEqual(hashes["alt"],hashes["taso_q"])
        self.assertEqual(probe.EDGE,probe.sha(probe.alt_edge.__file__))
        with self.assertRaises(ValueError):
            probe.flow.render((self.parent/"tw_lean.py").read_bytes())
        (self.path/"tw_live.py").write_text("raise AssertionError()")
        with self.assertRaisesRegex(RuntimeError,"drift"):
            probe.variants()

    def test_real_boundaries(self):
        programs,_ = probe.variants()
        # Match the captured row counts and cuts. Widths are deliberately
        # small for CPU tests. Only the TP4 runner reads the real tensors.
        original_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,original_threads)
        torch.set_num_threads(1)
        for n in (7184,7200,7722,7218):
            k = ((n+23)//24)*12
            idx,inv = order = self.control.indices(torch,"cpu",n,k)
            for packed_in,packed_out in ((False,True),(True,True),(True,False),(False,False)):
                data = inputs(n)
                cpu = CPU(data)
                reference = self.control.compute(cpu.torch,data,cpu.ar,cpu.norm)
                if packed_in:
                    data["res"] = data["res"].index_select(0,idx)
                data.update(packed_in=packed_in,packed_out=packed_out)
                if packed_out:
                    reference["res2"] = reference["res2"].index_select(0,idx)
                for name,run in programs.items():
                    cpu.calls.clear()
                    gathers = []
                    cats = []
                    def gather(x,dim,ids):
                        gathers.append((x.size(1),len(ids)))
                        return torch.index_select(x,dim,ids)
                    def cat(xs):
                        cats.append(xs[0].size(1))
                        return torch.cat(xs)
                    cpu.torch.index_select,cpu.torch.cat = gather,cat
                    result = run(cpu.torch,data,cpu.ar,cpu.norm,order,k,cpu.comm)
                    check_bits(self,result,reference)
                    self.assertTrue(result["q"].is_contiguous())
                    self.assertTrue(result["res2"].is_contiguous())
                    self.assertEqual(sum(r[0]=="ar" for r in cpu.calls),4)
                    qs = [r[2] for r in cpu.calls if r[0]=="wq"]
                    self.assertEqual(qs,[n] if name=="taso_q" else [k,n-k])
                    self.assertEqual(cats,[4,4] if name=="taso_q" else [4,5,4])
                    self.assertEqual(gathers.count((5,n)),int(name=="alt"))
                    self.assertEqual(sum(r[0]=="wait" for r in cpu.calls),10)

    def simulate(self, corrupt=None):
        d = inputs(80)
        cpu = CPU(d)
        t = cpu.torch
        for key in ("long","tensor","int32","int16","bfloat16","isfinite","stack"):
            setattr(t,key,getattr(torch,key))
        d.update(self.control.compute(t,d,cpu.ar,cpu.norm))
        cpu.synchronize = cpu.reset_peak_memory_stats = lambda:None
        cpu.memory_allocated = lambda:100
        cpu.max_memory_allocated = lambda:500
        inside = False
        votes = []
        calls = []
        def ar(x):
            if x.dtype==torch.int32:
                self.assertFalse(inside)
                votes.append(int(x.item()))
                x.mul_(4)
            else:
                self.assertTrue(inside)
                calls.append(x.shape)
                x.mul_(2)
        dist = SimpleNamespace(all_reduce=ar,barrier=lambda:None)
        burst = probe.base.burst
        def wrapped(t,call,depth,retain):
            nonlocal inside
            self.assertEqual(depth,2)
            inside=True
            saved,elapsed = burst(t,call,depth,retain)
            inside=False
            if len(votes)==1 and corrupt:
                saved[2][corrupt].view(torch.int16)[0,1] ^= 1
            return saved,elapsed
        with patch.object(Event,"synchronize",lambda self:None,create=True), \
             patch.object(Event,"elapsed_time",lambda self,other:other.time-self.time,create=True), \
             patch.object(probe.base,"burst",wrapped):
            result = probe.test_frame(t,dist,d,cpu.comm,cpu.norm)
        self.assertEqual(len(votes),2 if corrupt else 2*(1+probe.N))
        self.assertEqual(len(calls),len(votes)*4*probe.BURST)
        return result

    def test_bit_flip(self):
        for key in probe.FIELDS:
            row = self.simulate(key)
            self.assertFalse(row.get("complete"))
            self.assertEqual(row["trace"]["taso_q"]["failed"],[[],[],[key],[],[],[]])
            self.assertEqual(row["samples"],[])

    def test_four_rank_timing_and_rejections(self):
        row = self.simulate()
        row.update(step=17,layer=3,rows=80)
        geom = (17,3,80)
        hashes = row["compute_sha256"]
        ranks = [deepcopy(row) for _ in range(4)]
        for rank,w in enumerate(ranks):
            for i,rec in enumerate(w["samples"]):
                for j,name in enumerate(probe.ARMS):
                    values = rec["values"][name]
                    values.update(burst_ms=10000 if i<probe.WARM else 60+rank*6-j*6,
                                  wall_ms=10000 if i<probe.WARM else 90-rank*6-j*3,
                                  peak=450+rank-j*30)
        report = probe.summarize(geom,ranks,hashes)
        self.assertEqual(report["arms"]["alt"]["median_ms"],13)
        self.assertEqual(report["arms"]["alt"]["median_wall_ms"],15)
        self.assertEqual(report["arms"]["taso_q"]["peak_bytes"],423)
        delta = report["comparisons"]["taso_q_vs_alt"]
        self.assertEqual(delta["wins"],12)
        self.assertEqual(delta["wall_wins"],12)
        self.assertEqual(delta["paired_ms_saved"],1)
        self.assertEqual(delta["paired_wall_ms_saved"],0.5)
        self.assertEqual(delta["peak_bytes_saved"],30)
        self.assertEqual(sum(s["order"][0]=="alt" for s in row["samples"][probe.WARM:]),6)
        for fault in ("retained","timed","order","time","length","rank","wall","implementation"):
            bad = deepcopy(ranks)
            w = bad[3]
            sample = w["samples"][-1]
            if fault=="retained":
                w["trace"]["alt"]["failed"].pop()
            elif fault=="timed":
                sample["values"]["taso_q"]["failed"]=[["q"]]
            elif fault=="order":
                sample["order"].reverse()
            elif fault=="time":
                w["trace"]["alt"]["burst_ms"]=float("nan")
            elif fault=="length":
                w["samples"].pop()
            elif fault=="wall":
                sample["values"]["alt"]["wall_ms"]=float("inf")
            elif fault=="implementation":
                w["compute_sha256"]["taso_q"]="new"
            else:
                bad.pop()
            with self.subTest(fault=fault),self.assertRaises(RuntimeError):
                probe.summarize(geom,bad,hashes)


if __name__=="__main__":
    unittest.main()
