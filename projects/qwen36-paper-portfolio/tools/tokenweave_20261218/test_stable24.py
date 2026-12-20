"""Synthetic CPU ABI and gating checks, with the full 24 x 5120 BA shape."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import embed24
import stable24 as s


class Stable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.row=dict(start=63,q=131,loc=[[3,137],[7,139]])
        self.norm=torch.zeros((131,5120),dtype=torch.bfloat16)
        self.norm[:,:24]=torch.arange(131,dtype=torch.float)[:,None]+torch.arange(24)
        self.w=torch.eye(24,5120,dtype=torch.bfloat16)
        self.m=SimpleNamespace(gemm=torch.nn.functional.linear,weights={"ba":self.w})

    def test_native_digest_and_fringe(self):
        w=self.w.clone()
        norm=self.norm.clone()
        batches=[]
        observed=[]
        original=torch.bmm
        def bmm(a,b):
            batches.append(tuple(a.shape))
            self.assertEqual(tuple(b.shape),(4,5120,24))
            self.assertTrue(b.stride(0)>0)
            rows=a.view(-1,5120)
            self.assertFalse(rows[:63].any() or rows[-62:].any())
            self.assertTrue(torch.equal(rows[63:63+131],self.norm))
            return original(a,b)
        def gemm(x,y,bias):
            observed.append((len(x),len(y)))
            if len(y)==128:
                self.assertFalse(y[24:].any())
            return torch.nn.functional.linear(x,y,bias)
        self.m.gemm=gemm
        with patch.object(torch,"bmm",bmm):
            out=s.evaluate(torch,self.m,self.row,self.norm)
        self.assertEqual(batches,[(4,64,5120)]*3)
        self.assertEqual(observed,[(n,k) for n in (137,139,131) for k in (24,128)])
        self.assertEqual(out["grid"],dict(rows=64,blocks=4,left=63,right=62))
        pin=embed24.snapshot(torch,self.norm[:,:24])["sha"]
        self.assertEqual(out["native"],dict.fromkeys(s.LABELS,pin))
        self.assertTrue(out["native_invariant"])
        for method in out["methods"].values():
            self.assertTrue(method["invariant_and_matches_both"])
            self.assertEqual(method["sha256"],out["native"])
        self.assertTrue(torch.equal(w,self.w) and torch.equal(norm,self.norm))
        self.assertFalse(out["formal_performance"] or out["numerical_gate_passed"])
        json.dumps(out,allow_nan=False)

    def test_unequal_native_signed_zero_and_split_gates(self):
        # Only the historical A-shaped unpadded dispatch changes. The first
        # element goes from positive to negative zero, numerically equal.
        def gemm(x,w,bias):
            y=torch.nn.functional.linear(x,w,bias)
            if len(x)==137 and len(w)==24:
                y[3,0]=-0.0
                y[4,12]=1.0
            return y
        self.m.gemm=gemm
        result=s.evaluate(torch,self.m,self.row,self.norm)
        self.assertFalse(result["native_invariant"])
        for method in result["methods"].values():
            self.assertTrue(method["invariant"] and method["matches_R"] and method["matches_solo"])
            self.assertFalse(method["matches_A"] or method["matches_both"] or
                             method["invariant_and_matches_both"])
            self.assertEqual(method["checks"]["A"],
                             dict(rows=2,values=2,b_values=1,a_values=1,first=[0,0]))

    def test_same_schedule_match_does_not_imply_invariance(self):
        def gemm(x,w,bias):
            y=torch.nn.functional.linear(x,w,bias)
            if len(x)==139:
                y[8,1]=-99
            return y
        self.m.gemm=gemm
        result=s.evaluate(torch,self.m,self.row,self.norm)
        pad=result["methods"]["pad128"]
        self.assertTrue(pad["matches_both"])
        self.assertFalse(pad["invariant"] or pad["invariant_and_matches_both"])
        fixed=result["methods"]["bmm64"]
        self.assertTrue(fixed["invariant"] and fixed["matches_A"])
        self.assertFalse(fixed["matches_R"])

    def test_exact_grid_and_identical_layouts(self):
        self.row.update(start=0,q=64,loc=[[0,64],[0,64]])
        out=s.evaluate(torch,self.m,self.row,self.norm[:64])
        self.assertEqual(out["grid"],dict(rows=64,blocks=1,left=0,right=0))
        self.assertTrue(out["methods"]["bmm64"]["invariant_and_matches_both"])

    def test_refusals(self):
        for row in (dict(self.row,start=65535),dict(self.row,loc=[[0,131],[1,131]]),
                    dict(self.row,loc=[[False,131],[0,131]])):
            with self.assertRaises(ValueError):
                s.evaluate(torch,self.m,row,self.norm)
        with self.assertRaisesRegex(ValueError,"weight ABI"):
            s.evaluate(torch,self.m,self.row,self.norm.float())
        self.norm[2,0]=float("nan")
        with self.assertRaisesRegex(ValueError,"nonfinite"):
            s.evaluate(torch,self.m,self.row,self.norm)


if __name__=="__main__":
    unittest.main()
