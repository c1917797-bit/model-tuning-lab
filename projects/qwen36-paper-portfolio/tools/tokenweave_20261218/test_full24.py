"""Verify the frozen GDN A/A controls independently of measured full frames."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import full24 as f
import test_norm24
from test_weave import CPU, Event, inputs
import test_xy23 as fixture


class Full(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Selection.setUpClass.__func__(cls)

    def setUp(self):
        test_norm24.Propagation.setUp(self)

    def test_isolation_and_frozen_coverage(self):
        cfg,_=f.plan(None)
        old,_=f.n.plan(None)
        self.assertNotEqual(cfg["pin"],old["pin"])
        for _,_,n in f.FRAMES:
            row=cfg["layouts"][str(n)]
            self.assertEqual(row["A"],row["B"])
            if n in f.FULL:
                self.assertEqual(row,old["layouts"][str(n)])
            else:
                self.assertEqual(row["candidate_sha256"],f.xy.LEAN)
                self.assertEqual(row["logical_bytes_avoided_per_rank"],0)
                self.assertIn("ba",row["fields"])
        with patch.object(f.runner,"FRAMES",list(reversed(f.FRAMES))):
            with self.assertRaisesRegex(RuntimeError,"frame identity"):
                f.plan(None)

    def test_four_frame_audit_and_no_gdn_speed_vote(self):
        cfg,_=f.plan(None)
        for loser in (7184,7218):
            out=self.stack.parent/str(loser)/"results"
            out.mkdir(parents=True,mode=0o700)
            (out.parent/"exit_code").write_text("0")
            for rank in range(4):
                rows=[]
                for g in f.FRAMES:
                    row=fixture.Selection.mock_workers(self,g,cfg["layouts"][str(g[2])])[rank]
                    if g[2]==loser and rank==3:
                        for item in row["samples"]:
                            item["values"]["B"]["burst_ms"]=76
                    rows.append(row)
                doc=dict(config=cfg,rank=rank,physical=rank+2,frames=rows)
                (out/f"rank-{rank}.json").write_text(json.dumps(doc))
            with patch.object(f.runner.tw_inputs,"private"):
                report=f.audit(None,out,cfg["pin"])
                self.assertEqual(report["full_candidate_for_holdout"],loser==7184)
                self.assertFalse(any(r["candidate_for_holdout"] for r in report["frames"]
                                     if r["unchanged_control"]))
                self.assertEqual(report["exact_output_checks"],2240)
                rows[0]["layout"]["B"]={"k":1}
                (out/"rank-3.json").write_text(json.dumps(doc))
                with self.assertRaisesRegex(RuntimeError,"frame or coverage"):
                    f.audit(None,out,cfg["pin"])

    def probe(self,n,bad=False):
        d=inputs(n)
        cpu=CPU(d)
        t=cpu.torch
        for name in ("long","tensor","int32","int16","bfloat16","isfinite","stack"):
            setattr(t,name,getattr(torch,name))
        d.update(self.f.control.compute(t,d,cpu.ar,cpu.norm))
        cpu.synchronize=cpu.reset_peak_memory_stats=lambda:None
        cpu.memory_allocated=lambda:100
        cpu.max_memory_allocated=lambda:300
        w=torch.arange(96).reshape(24,4).bfloat16()
        active=False
        widths=[]
        calls=[]
        def linear(x,weight):
            if weight is not w:
                return cpu.linear(x,weight)
            self.assertTrue(torch.equal(x,d["norm2"]))
            calls.append(len(x))
            ba=torch.nn.functional.linear(x.float(),w.float()).bfloat16()
            if bad and active and len(widths)==2:
                ba.view(torch.int16)[0,1]^=1
            return ba
        def select(x,dim,ids):
            if active and len(ids)==n:
                widths[-1].append(x.shape[-1])
            return torch.index_select(x,dim,ids)
        t.nn.functional.linear=linear
        t.index_select=select
        dist=SimpleNamespace(all_reduce=lambda x:x.mul_(4 if x.dtype==torch.int32 else 2),
                             barrier=lambda:None,get_rank=lambda:0)
        original=f.base.burst
        def burst(*args):
            nonlocal active
            active=True
            widths.append([])
            result=original(*args)
            active=False
            return result
        with patch.object(Event,"synchronize",lambda self:None,create=True), \
                patch.object(Event,"elapsed_time",lambda self,e:e.time-self.time,create=True), \
                patch.object(f.base,"burst",burst), \
                patch.dict(f.scope,device_weight=lambda *a:w):
            row=f.test_frame(t,dist,d,cpu.comm,cpu.norm)
        self.assertEqual(widths[:2],[[4,5]*6,([4,5] if n in f.CONTROL else [5])*6])
        self.assertEqual(len(calls),1+6*len(widths) if n in f.CONTROL else 0)
        if bad:
            self.assertFalse(row["samples"])
            self.assertEqual(row["trace"]["B"]["failed"],[["ba"]]*6)
            self.assertNotIn("complete",row)
        else:
            self.assertTrue(row["complete"])
            self.assertEqual(len(widths),30)

    def test_real_row_counts_and_operation_order(self):
        for _,_,n in f.FRAMES:
            with self.subTest(rows=n):
                self.probe(n)

    def test_ba_control_failure_rejects_before_timing(self):
        self.probe(7184,True)


if __name__=="__main__":
    unittest.main()
