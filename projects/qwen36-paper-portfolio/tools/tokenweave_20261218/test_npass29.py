"""Production C source and real selector geometry with tiny CPU feature widths."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import cross26_build
import npass29 as p
import test_norm24
from test_weave import CPU, Event, inputs
import test_xy23 as fixture


class TestScreen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Selection.setUpClass.__func__(cls)
        cross26_build.deploy(cls.stack,cls.stack.parent/"tw26c32",route="logical",create=True)

    def setUp(self):
        test_norm24.Propagation.setUp(self)
        for obj in (patch.dict(os.environ,Q38_TILE28="Z"),patch.object(p.z,"MODE","Z")):
            obj.start()
            self.addCleanup(obj.stop)

    def test_owner_exclusive_and_pinned(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"npass29_owner.sh"
            with patch.object(p,"OWNER",str(path)):
                info = p.owner(True)
                self.assertEqual(p.owner(),info)
                self.assertIn(b'Q38_TILE28=Z Q38_BA_FMT=2',path.read_bytes())
                with self.assertRaises(FileExistsError):
                    p.owner(True)
                path.write_bytes(b"drift")
                with self.assertRaisesRegex(RuntimeError,"owner script"):
                    p.owner()

    def test_anchor_precedes_existing_merge(self):
        raw = p.original()
        candidate = p.render(raw)
        self.assertEqual(candidate.replace(p.FULL.encode(),b""),raw)
        self.assertLess(candidate.index(p.FULL.encode()),candidate.index(p.ANCHOR.encode()))
        with self.assertRaisesRegex(RuntimeError,"drift"):
            p.render(candidate)
        self.assertIsNot(p.program(False)[0]._cross_orders,p.program(False)[0]._cross_orders)

    def run_frame(self,n,corrupt=None):
        d = inputs(n)
        cpu = CPU(d)
        t = cpu.torch
        for key in ("long","tensor","int32","int16","bfloat16","isfinite","stack"):
            setattr(t,key,getattr(torch,key))
        d.update(self.f.control.compute(t,d,cpu.ar,cpu.norm,trace=True))
        cpu.calls.clear()
        cpu.synchronize = cpu.reset_peak_memory_stats = lambda:None
        cpu.memory_allocated = lambda:100
        cpu.max_memory_allocated = lambda:300
        weight = torch.arange(24*4,dtype=torch.float).reshape(24,4).bfloat16()
        ba_seen,merges = [],[]
        def linear(x,w):
            if w is not weight:
                return cpu.linear(x,w)
            self.assertTrue(torch.equal(x,d["norm2"]))
            ba_seen.append(len(x))
            y = torch.nn.functional.linear(x.float(),w.float()).bfloat16()
            if corrupt=="ba" and len(ba_seen)==8:
                y.view(torch.int16)[0,1]^=1
            return y
        def cat(xs,dim=0):
            if len(xs)==36:
                merges.append(xs[0].shape[-1])
            return torch.cat(xs,dim=dim)
        t.nn.functional.linear = linear
        t.cat = cat
        if corrupt=="up":
            d["up"].view(torch.int16)[0,1]^=1
        dist = SimpleNamespace(all_reduce=lambda x:x.mul_(4 if x.dtype==torch.int32 else 2),
                               barrier=lambda:None,get_rank=lambda:0)
        with patch.object(Event,"synchronize",lambda self:None,create=True), \
             patch.object(Event,"elapsed_time",lambda self,e:e.time-self.time,create=True), \
             patch.dict(p._scope,nz=lambda t,d,full:d,device_weight=lambda *a:weight):
            row = p.test_frame(t,dist,d,cpu.comm,cpu.norm)
        if corrupt=="ba":
            self.assertEqual(row["trace"]["B"]["failed"][0],["ba"])
        elif corrupt=="up":
            self.assertEqual(row["preflight"]["A"]["failed"],["up"])
        else:
            self.assertTrue(row["complete"])
            full = n in p.f.FULL
            self.assertEqual(merges.count(4),91*(1 if full else 2))
            self.assertEqual(merges.count(5),182)
            self.assertEqual(len(ba_seen),0 if full else 181)
            self.assertEqual(row["routes"]["B"]["norm_pieces"],90 if full else 0)
            self.assertEqual(row["routes"]["A"]["norm_pieces"],0)
            self.assertEqual(row["preflight"]["B"]["merges"],[5] if full else [4,5])
        return row

    def test_four_geometries(self):
        for _,_,n in p.f.FRAMES:
            with self.subTest(n=n):
                self.run_frame(n)

    def test_checks_before_bursts(self):
        for n,bad in ((7184,"ba"),(7218,"up")):
            row = self.run_frame(n,bad)
            self.assertEqual(row["samples"],[])
            self.assertNotIn("complete",row)

    def test_audit_and_per_worker_rejection(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(p,"OWNER",str(Path(tmp)/p.OWNER)), \
             patch.object(p.runner.tw_inputs,"private"):
            p.owner(True)
            cfg,_ = p.plan(None)
            out = Path(tmp)/"results"
            out.mkdir()
            (out.parent/"exit_code").write_text("0")
            for rank in range(4):
                frames = []
                for geom in p.f.FRAMES:
                    n = geom[2]
                    full = n in p.f.FULL
                    desc = cfg["layouts"][str(n)]
                    row = fixture.Selection.mock_workers(self,geom,desc)[rank]
                    row.update(compute_sha256=p.LEAN,routes={},preflight={})
                    for key in p.ARMS:
                        row["routes"][key] = p.proof(full,key,desc,True)
                        expected = ([] if full and key=="B" else [5120])+[3584 if full else 4096]
                        row["preflight"][key] = dict(failed=[],calls=p.m.schedule(desc[key]),
                                                     merges=expected)
                    frames.append(row)
                path=out/f"rank-{rank}.json"
                doc=dict(config=cfg,frames=frames,rank=rank,physical=rank+2)
                path.write_text(json.dumps(doc))
            def audit():
                path.write_text(json.dumps(doc))
                return p.audit(None,out,cfg["pin"])
            report = audit()
            self.assertEqual(report["preflight_bf16_checks"],352)
            self.assertEqual(report["exact_output_checks"],2240)
            self.assertEqual(report["full_norm2_skips_in_bursts"],720)
            self.assertTrue(report["full_candidate_for_holdout"])
            self.assertFalse(any(f["candidate_for_holdout"] for f in report["frames"]
                                 if f["unchanged_control"]))
            frames[1]["routes"]["B"]["norm_pieces"]-=1
            with self.assertRaisesRegex(RuntimeError,"hit count"):
                audit()
            frames[1]["routes"]["B"]["norm_pieces"]+=1
            frames[0]["preflight"]["B"]["merges"]=[4096]
            with self.assertRaisesRegex(RuntimeError,"preflight"):
                audit()
            frames[0]["preflight"]["B"]["merges"]=[5120,4096]
            for sample in frames[1]["samples"]:
                sample["values"]["B"]["burst_ms"] = 59.9
            self.assertFalse(audit()["full_candidate_for_holdout"])


if __name__=="__main__":
    unittest.main()
