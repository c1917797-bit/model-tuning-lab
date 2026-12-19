"""CPU BF16 and timing-boundary checks for ALT. No device execution."""
from copy import deepcopy
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

import alt_edge as alt
import lean_depth
import lean_variant
from test_weave import CPU, Event, check_bits, inputs


class Alt(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("Q38_TW_RESTORE",None)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)/"variant"
        files = lean_depth.render(alt.HERE,alt.HERE/"tw_lean.py",6,6)
        lean_variant.materialize(self.folder,files,True)
        control,lean,_ = alt.base.deployed(self.folder)
        for key,value in (("control",control),("lean",lean)):
            context = patch.object(alt.base,key,value,create=True)
            context.start()
            self.addCleanup(context.stop)

    def test_hash_binding(self):
        self.assertEqual(alt.sha(alt.base.__file__),alt.DEPTH_PIN)
        _,hashes = alt.variants(alt.base.lean)
        self.assertEqual(len(set(hashes.values())),2)
        (self.folder/"tw_lean.py").write_text("raise AssertionError()")
        with self.assertRaisesRegex(RuntimeError,"frozen select"):
            alt.variants(alt.base.lean)

    def test_narrow_row_mapping_and_same_boundary(self):
        programs,_ = alt.variants(alt.base.lean)
        for n in (74,80,96,98):
            k = ((n+23)//24)*12
            idx,inv = alt.base.control.indices(torch,"cpu",n,k)
            data = inputs(n)
            cpu = CPU(data)
            ref = alt.base.control.compute(cpu.torch,data,cpu.ar,cpu.norm)
            packed = torch.index_select(data["res"],0,idx)
            args = dict(data,res=packed)
            for name,fn in programs.items():
                aliases,ops = [],[]
                def norm(a,r,w):
                    if w is data["w1"]:
                        aliases.append((r.untyped_storage().data_ptr()==packed.untyped_storage().data_ptr(),
                                        r.storage_offset(),r.is_contiguous()))
                    return cpu.norm(a,r,w)
                def gather(x,dim,ids):
                    ops.append("gather")
                    return torch.index_select(x,dim,ids)
                def join(xs):
                    ops.append("cat")
                    return torch.cat(xs)
                cpu.torch.index_select,cpu.torch.cat = gather,join
                out = fn(cpu.torch,args,cpu.ar,norm,(idx,inv),k,cpu.comm)
                self.assertEqual(ops[-5:],["cat","gather","cat","gather","cat"])
                self.assertEqual(ops.count("gather"),7 if name=="restore_gather" else 4)
                self.assertTrue(out["res2"].is_contiguous())
                if name=="packed_view":
                    self.assertEqual(aliases,[(True,0,True),(True,k*packed.size(1),True)])
                else:
                    self.assertEqual(aliases,[(False,0,True)]*2)
                check_bits(self,out,dict(ref,res2=ref["res2"].index_select(0,idx)))
                check_bits(self,dict(out,res2=out["res2"].index_select(0,inv)),ref)
                self.assertTrue(torch.equal(packed,data["res"].index_select(0,idx)))

    def simulate(self,corrupt=None):
        data = inputs(80)
        cpu = CPU(data)
        t = cpu.torch
        for key in ("long","tensor","int32","int16","bfloat16","isfinite","stack"):
            setattr(t,key,getattr(torch,key))
        data.update(alt.base.control.compute(t,data,cpu.ar,cpu.norm))
        cpu.synchronize = cpu.reset_peak_memory_stats = lambda:None
        cpu.memory_allocated = lambda:100
        cpu.max_memory_allocated = lambda:500
        calls,prepack,outside = [],[],[]
        inside = False
        def ar(x):
            if x.dtype==torch.int32:
                self.assertFalse(inside)
                calls.append("vote")
                x.mul_(4)
            else:
                self.assertTrue(inside)
                calls.append("ar")
                x.mul_(2)
        def select(x,dim,ids):
            if x is data["res"]:
                self.assertFalse(inside)
                prepack.append(1)
            elif not inside:
                outside.append(1)
            return torch.index_select(x,dim,ids)
        t.index_select = select
        dist = NS(all_reduce=ar,barrier=lambda:calls.append("barrier"))
        burst = alt.base.burst
        def wrapped(t,call,depth,retain):
            nonlocal inside
            self.assertEqual(depth,2)
            inside = True
            saved,elapsed = burst(t,call,depth,retain)
            inside = False
            if corrupt and len(outside)==alt.BURST:
                saved[2][corrupt].view(torch.int16)[0,1] ^= 1
            return saved,elapsed
        with patch.object(Event,"synchronize",lambda self:None,create=True), \
             patch.object(Event,"elapsed_time",lambda self,other:other.time-self.time,create=True), \
             patch.object(alt.base,"burst",wrapped):
            frame = alt.test_frame(t,dist,data,cpu.comm,cpu.norm)
        self.assertEqual(prepack,[1])
        self.assertEqual(len(outside),2*(alt.BURST+(0 if corrupt else alt.N)))
        self.assertEqual(calls,(["barrier"]+["ar"]*(4*alt.BURST)+["vote"])*
                         (2 if corrupt else 2*(1+alt.N)))
        return frame

    def test_any_return_bit_flip_rejected(self):
        for key in alt.FIELDS:
            frame = self.simulate(key)
            self.assertFalse(frame.get("complete"))
            self.assertEqual(frame["trace"]["packed_view"]["failed"],[[],[],[key],[],[],[]])
            self.assertEqual(frame["samples"],[])

    def test_tp4_audit(self):
        frame = self.simulate()
        self.assertTrue(frame["complete"])
        frame.update(step=17,layer=3,rows=80)
        ranks = [deepcopy(frame) for _ in range(4)]
        for rank,w in enumerate(ranks):
            for i,row in enumerate(w["samples"]):
                for j,a in enumerate(alt.ARMS):
                    row["values"][a]["burst_ms"] = 10000 if i<alt.WARM else 60+rank*6-j*6
                    row["values"][a]["peak"] += rank
        geometry = (17,3,80)
        report = alt.summarize(geometry,ranks)
        self.assertEqual(report["arms"]["packed_view"]["median_ms"],12)
        self.assertEqual(report["arms"]["packed_view"]["peak_bytes"],403)
        delta = report["comparisons"]["packed_view_vs_restore_gather"]
        self.assertEqual(delta["wins"],alt.PAIRS)
        self.assertEqual(delta["paired_ms_saved"],1)
        self.assertEqual(sum(alt.sequence(i)[0]=="packed_view" for i in range(alt.WARM,alt.N)),6)
        for fault in ("retained","timed","order","time","length","rank"):
            bad = deepcopy(ranks)
            w = bad[3]
            sample = w["samples"][-1]
            if fault=="retained":
                w["trace"]["packed_view"]["failed"][2]=["res2"]
            elif fault=="timed":
                sample["values"]["restore_gather"]["failed"]=[["q"]]
            elif fault=="order":
                sample["order"].reverse()
            elif fault=="time":
                sample["values"]["packed_view"]["burst_ms"]=float("nan")
            elif fault=="length":
                w["trace"]["restore_gather"]["failed"].pop()
            else:
                bad.pop()
            with self.subTest(fault=fault),self.assertRaises(RuntimeError):
                alt.summarize(geometry,bad)


if __name__=="__main__":
    unittest.main()
