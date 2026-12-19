"""CPU contract tests for the six-call TP4 projection replay."""
from copy import deepcopy
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

import depth_replay as replay
import lean_depth
import lean_variant
from test_weave import CPU, Event, inputs


class Replay(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("Q38_TW_RESTORE",None)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)/"variant"
        files = lean_depth.render(replay.HERE,replay.HERE/"tw_lean.py",6,6)
        lean_variant.materialize(self.folder,files,True)
        control,lean,_ = replay.deployed(self.folder)
        for key,value in (("control",control),("lean",lean)):
            context = patch.object(replay,key,value,create=True)
            context.start()
            self.addCleanup(context.stop)

    def test_deployment(self):
        self.assertIs(replay.lean.reference,replay.control)
        self.assertEqual(replay.lean.RESTORE,"select")
        self.assertEqual(replay.sha(self.folder/"LEAN_VARIANT.json"),replay.VARIANT_PIN)
        with patch.dict(os.environ,Q38_TW_RESTORE="copy"),self.assertRaises(ValueError):
            replay.deployed(self.folder)
        (self.folder/"tw_stream.py").write_text("raise AssertionError()")
        with self.assertRaisesRegex(ValueError,"deployment drift"):
            replay.deployed(self.folder)

    def test_exact_host_waits_no_intervening_barriers(self):
        for depth in (1,2):
            for retain in (True,False):
                log = []
                class Marker:
                    def __init__(self,enable_timing=False):
                        self.timing = enable_timing
                    def record(self):
                        self.index = len(calls)-1
                    def synchronize(self):
                        log.append(("finish" if self.timing else "wait",self.index))
                    def elapsed_time(self,other):
                        return 42
                calls = []
                def execute():
                    log.append(("launch",len(calls)))
                    calls.append(object())
                    return calls[-1]
                slots,ms = replay.burst(NS(npu=NS(Event=Marker)),execute,depth,retain)
                expected = []
                for i in range(replay.BURST):
                    if i>=depth:
                        expected.append(("wait",i-depth))
                    expected.append(("launch",i))
                self.assertEqual(log,expected+[("finish",replay.BURST-1)])
                self.assertEqual((slots,ms),(calls if retain else calls[-1:],42))

    def simulate(self, corrupt=False):
        data = inputs(80)
        cpu = CPU(data)
        t = cpu.torch
        for key in ("long","tensor","int32","int16","bfloat16","isfinite","stack"):
            setattr(t,key,getattr(torch,key))
        data.update(replay.control.compute(t,data,cpu.ar,cpu.norm))
        cpu.synchronize = cpu.reset_peak_memory_stats = lambda:None
        cpu.memory_allocated = lambda:100
        cpu.max_memory_allocated = lambda:500
        calls = []
        def ar(x):
            if x.dtype==torch.int32:
                calls.append("vote")
                x.mul_(4)
            else:
                calls.append("ar")
                x.mul_(2)
        dist = NS(all_reduce=ar,barrier=lambda:calls.append("barrier"))
        original = replay.lean.compute
        count = 0
        def compute(*a,**kw):
            nonlocal count
            out = original(*a,**kw)
            count += 1
            if corrupt and count==3:
                out["q"].view(torch.int16)[0,1] ^= 1
            return out
        with patch.object(Event,"synchronize",lambda self:None,create=True), \
             patch.object(Event,"elapsed_time",lambda self,other:other.time-self.time,create=True), \
             patch.object(torch.Tensor,"record_stream",lambda *a:None), \
             patch.object(replay.lean,"compute",compute):
            frame = replay.test_frame(t,dist,data,cpu.comm,cpu.norm)
        self.assertEqual(calls,(["barrier"]+["ar"]*(4*replay.BURST)+["vote"])*
                         (2 if corrupt else len(replay.ARMS)*(1+replay.N)))
        return frame

    def test_delayed_bit_flip(self):
        frame = self.simulate(True)
        self.assertFalse(frame.get("complete"))
        self.assertEqual(frame["trace"]["select1"]["failed"],[[],[],["q"],[],[],[]])
        self.assertEqual(frame["samples"],[])

    def test_rank_replay_and_audit(self):
        frame = self.simulate()
        self.assertTrue(frame["complete"])
        frame.update(step=17,layer=3,rows=80)
        ranks = [deepcopy(frame) for _ in range(4)]
        for rank,w in enumerate(ranks):
            for i,row in enumerate(w["samples"]):
                for j,a in enumerate(replay.ARMS):
                    row["values"][a]["burst_ms"] = 10000 if i<replay.WARM else 60+rank*6-j*6
                    row["values"][a]["peak"] += rank
        geometry = (17,3,80)
        report = replay.summarize(geometry,ranks)
        self.assertEqual(report["arms"]["select2"]["median_ms"],11)
        self.assertEqual(report["arms"]["select2"]["peak_bytes"],403)
        self.assertEqual(report["comparisons"]["select2_vs_select1"]["wins"],replay.PAIRS)
        self.assertEqual(report["comparisons"]["select2_vs_weave1"]["paired_ms_saved"],2)
        for j in range(3):
            self.assertEqual([sum(replay.sequence(i)[j]==a for i in range(replay.WARM,replay.N))
                              for a in replay.ARMS],[4]*3)
        for fault in ("retained","timed","order","time","length","rank"):
            bad = deepcopy(ranks)
            w = bad[3]
            sample = w["samples"][-1]
            if fault=="retained":
                w["trace"]["select2"]["failed"][2]=["res2"]
            elif fault=="timed":
                sample["values"]["weave1"]["failed"]=[["q"]]
            elif fault=="order":
                sample["order"].reverse()
            elif fault=="time":
                sample["values"]["select1"]["burst_ms"]=float("nan")
            elif fault=="length":
                w["trace"]["select1"]["failed"].pop()
            else:
                bad.pop()
            with self.subTest(fault=fault),self.assertRaises(RuntimeError):
                replay.summarize(geometry,bad)


if __name__=="__main__":
    unittest.main()
