"""CPU mapping proofs, branch rejection and replay-accounting tests."""
from collections import Counter
import copy
from unittest.mock import patch
import unittest

import torch

import smooth25 as s
import test_hyper24 as fixture
import test_xy23 as layout_fixture


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        layout_fixture.Selection.setUpClass.__func__(cls)

    def setUp(self):
        layout_fixture.Selection.setUp(self)
        self.cfg=s.plan(None)[0]

    def test_routes(self):
        cfg=copy.deepcopy(self.cfg)
        self.assertEqual(cfg.pop("pin"),s.identity(cfg))
        self.assertEqual([len(x["jobs"]) for x in cfg["runs"].values()],[9,3,6,6])
        self.assertEqual(len(set(cfg["variant_sha256"].values())),3)
        self.assertEqual(set(Counter(map(tuple,cfg["order"][2:])).values()),{2})
        for _,_,n in s.FRAMES:
            k=cfg["layouts"][str(n)]["k"]
            route=cfg["runs"][str(n)]
            order,inverse=self.flow.permutations(n,k)
            x=torch.arange(n*3).reshape(n,3)
            pieces=[s.gather(torch,x,runs) for runs in route["physical"]]
            self.assertTrue(torch.equal(torch.cat(pieces),x[order]))
            self.assertEqual([len(v) for v in pieces],[k,k,n-2*k])
            self.assertTrue(torch.equal(s.scatter(torch,pieces,route["logical"]),x))
            w=torch.tensor([[3.,4.,5.],[-1.,-2.,1.]])
            out=s.direct(torch,[v.float() for v in pieces],w,route,True)
            self.assertTrue(torch.equal(out,x.float()@w.t()))

    def test_mapping_rejects_bad_reference(self):
        with patch.object(self.flow,"permutations",return_value=([],[])):
            with self.assertRaisesRegex(RuntimeError,"selector drift"):
                s.mapping(self.flow,7200,2304)

    def test_entire_even_range_without_assuming_a_dynamic_deployment(self):
        sizes=Counter()
        for n in range(7168,8065,2):
            route=s.mapping(self.flow,n,s.xy.tri21_flow.width(n))
            self.assertEqual(len(route["logical"]),36)
            self.assertEqual(route["virtual_rows"],0)
            sizes[len(route["jobs"])]+=1
        self.assertEqual(set(sizes),{3,6,9,18})
        self.assertEqual(sum(sizes.values()),449)

    def test_queue_plan_outside_checkout(self):
        import os
        import shutil
        import subprocess
        import sys
        root=self.stack.parent
        work=root/"smooth25"
        capture=root/"tw35_for_smooth"
        work.mkdir()
        capture.mkdir()
        for name in (*s.xy.SOURCES,*s.PINS,"smooth25_owner.sh","smooth25.py"):
            shutil.copy(s.HERE/name,work/name)
        for name in ("tw_capture.py","tw_inputs.py","tw_frames.py","audit_tw.py"):
            shutil.copy(s.HERE/name,capture/name)
        env=dict(os.environ,Q38_TW_LIB=str(capture),Q38_FFN_LIB=str(s.base.FFN))
        code="""import smooth25 as s
from unittest.mock import patch
assert s.runner.tw_stream is s.base.control
with patch.object(s.base,"reference_plan",return_value=({"plan_sha":s.base.CAPTURE,"sources":{}},[])):
    cfg,_=s.plan(None)
print(cfg["variant_sha256"]["B"])
"""
        output=subprocess.check_output([sys.executable,"-B","-c",code],cwd=work,env=env)
        self.assertEqual(output.decode().strip(),self.cfg["variant_sha256"]["B"])

    def frame(self,fail=None):
        d,sim,_=fixture.Replay.prepare(self,7184)
        t=d[0]
        def bmm(a,w,out):
            sim.op("bmm",a,1)
            if fail=="unsupported":
                raise NotImplementedError("BMM stride")
            out_fp=torch.bmm(a.float(),w.float())
            out.copy_(out_fp)
            if fail=="mismatch":
                out[0,0,0]=float("nan")
            return out
        t.bmm=bmm
        # The same sealed fixture controls native operator numerics and queues.
        info=s.test_frame(*d[:-1])
        info.update(step=17,layer=3,rows=7184)
        self.assertTrue(info["complete"])
        self.assertEqual(info["full"],{a:[] for a in s.ARMS})
        return info

    def test_bursts(self):
        info=self.frame()
        report=s.summarize(self.cfg,s.FRAMES[0],[info]*4)
        self.assertTrue(report["terminal"]["all_exact"])
        self.assertEqual(report["terminal"]["mismatches_per_rank"],[0]*4)
        self.assertEqual(set(report["pairs"]),{"B_vs_A","B_vs_C","C_vs_A"})
        info["samples"][2]["values"]["C"]["failed"]=[["q"]]
        with self.assertRaisesRegex(RuntimeError,"invalid burst"):
            s.summarize(self.cfg,s.FRAMES[0],[info]*4)

    def test_unsupported(self):
        info=self.frame("unsupported")
        self.assertFalse(s.summarize(self.cfg,s.FRAMES[0],[info]*4)["terminal"]["all_exact"])
        self.assertEqual(info["terminal"]["samples"],[])
        info["terminal"]["all_exact"]=True
        with self.assertRaisesRegex(RuntimeError,"invalid rejection"):
            s.summarize(self.cfg,s.FRAMES[0],[info]*4)

    def test_direct_mismatch(self):
        info=self.frame("mismatch")
        self.assertEqual(info["terminal"]["samples"],[])
        report=s.summarize(self.cfg,s.FRAMES[0],[info]*4)
        self.assertEqual(report["terminal"]["mismatches_per_rank"],[9]*4)
        info["terminal"]["mismatches"]=0
        with self.assertRaisesRegex(RuntimeError,"terminal mismatch"):
            s.summarize(self.cfg,s.FRAMES[0],[info]*4)
