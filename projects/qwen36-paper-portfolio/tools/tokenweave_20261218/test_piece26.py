"""Only CPU dependency, mapping and receipt checks. No NPU timing."""
import copy
import json
import unittest
from unittest.mock import patch

import torch

import piece26 as p
import test_hyper24 as fixture
import test_xy23 as layout_fixture


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        layout_fixture.Selection.setUpClass.__func__(cls)

    def setUp(self):
        layout_fixture.Selection.setUp(self)
        self.cfg=p.plan(None)[0]

    def test_selective_writes_and_bounds(self):
        parent=p.j.plan(None)[0]
        self.assertEqual(self.cfg["parent_join_sha256"],parent["pin"])
        for a in p.ARMS:
            self.assertEqual(self.cfg["variant_sha256"][a]==parent["variant_sha256"][a],a!="B")
        for _,_,n in p.FRAMES:
            route=self.cfg["runs"][str(n)]
            jobs=p.grouped(route)
            # Include nonzero offsets and guard rows on both sides.
            x=torch.arange((n+2)*3).reshape(n+2,3)[1:-1]
            y=torch.full((n+2,3),-1)
            for i,spans in enumerate(route["physical"]):
                block=p.screen.gather(torch,x,spans)
                offset=torch.cat((x[:1],block),dim=0)[1:]
                p.place(y[1:-1],offset,jobs[i])
                self.assertEqual(int((y[:,0]!=-1).sum()),sum(v[1] for spans in route["physical"][:i+1] for v in spans))
                self.assertTrue((y[[0,-1]]==-1).all())
            self.assertTrue(torch.equal(y[1:-1],x))
            bad=copy.deepcopy(route)
            bad["jobs"][-1][2]+=1
            with self.assertRaisesRegex(RuntimeError,"logical row drift"):
                p.grouped(bad)

    def test_reject_before_timing(self):
        args,_,_=fixture.Replay.prepare(self,7184)
        s=p.Session(None,0)
        s.frames=list(p.FRAMES)
        with patch.object(p,"place",return_value=None),patch.object(p.screen.base,"burst",side_effect=AssertionError):
            z=s.execute(*args[:-1])
        self.assertEqual(z["full"],{"A":[],"C":[],"B":["q"]})
        self.assertNotIn("complete",z)
        self.assertEqual(s.passed,0)
        self.assertEqual(list(s),p.FRAMES)

    def test_all_frames_before_timing_and_audit(self):
        session=p.Session(None,0)
        session.frames=list(p.FRAMES)
        frames=[]
        for i,(step,layer,n) in enumerate(session):
            args,_,_=fixture.Replay.prepare(self,n)
            if i<4:
                with patch.object(p.screen.base,"burst",side_effect=AssertionError):
                    z=session.execute(*args[:-1])
            else:
                z=session.execute(*args[:-1])
            self.assertTrue(z["complete"])
            z.update(step=step,layer=layer,rows=n)
            frames.append(z)
        self.assertEqual(len(frames),8)
        out=self.stack.parent/"piece26-owner"/"results"
        out.mkdir(parents=True)
        (out.parent/"exit_code").write_text("0")
        def verify():
            for rank in range(4):
                doc=dict(rank=rank,physical=rank+2,config=self.cfg,frames=frames)
                (out/f"rank-{rank}.json").write_text(json.dumps(doc))
            with patch.object(p.runner.tw_inputs,"private"):
                return p.audit(None,out,self.cfg["pin"])
        r=verify()
        self.assertEqual(r["including_preflight_checks"],3936)
        self.assertEqual(r["exact_chain_checks"],3408)
        self.assertFalse(r["model_claim"] or r["faster_and_lower_peak_vs_C"])
        self.assertTrue(all(set(row["pairs"])=={"B_vs_A","B_vs_C","C_vs_A"} for row in r["frames"]))
        frames[1]["full"]["B"]=["q"]
        with self.assertRaisesRegex(RuntimeError,"preflight"):
            verify()
        frames[1]["full"]["B"]=[]
        frames[4]["samples"][3]["values"]["B"]["failed"]=[["q"]]
        with self.assertRaisesRegex(RuntimeError,"invalid burst"):
            verify()


if __name__=="__main__":
    unittest.main()
