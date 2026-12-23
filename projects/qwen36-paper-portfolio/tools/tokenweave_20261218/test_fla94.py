"""Contracts for the isolated S94 FLA adaptation. CPU only."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

import fla94 as f


class Contract(unittest.TestCase):
    def test_fusion_inputs(self):
        q, k, v = [torch.randn(1,8,2,4).bfloat16() for _ in range(3)]
        g, b = [torch.randn(1,8,2) for _ in range(2)]
        h = torch.randn(1,2,4,4)
        y = torch.zeros_like(q)
        op = Mock(return_value=(y,h.transpose(-1,-2),None))
        meta = SimpleNamespace(keep_meta=None,cu_seqlens_host=[0,8],
                               chunk_indices_chunk64_host=[0,0])
        out,state=f.fused(torch,op,meta,.5,q,k,v,g,b,h)
        self.assertIs(out,y)
        self.assertTrue(torch.equal(state,h))
        args,kw=op.call_args
        for raw,x in zip((q,k,v),args):
            self.assertTrue(torch.equal(raw.transpose(1,2),x) and x.is_contiguous())
        self.assertTrue(torch.equal(args[3],g) and torch.equal(args[4],b.bfloat16()))
        self.assertTrue(torch.equal(kw["initial_state"],h.transpose(-1,-2)))
        self.assertTrue(kw["use_qk_l2norm_in_kernel"] and kw["output_final_state"])
        self.assertEqual(kw["layout"],"BNSD")
        self.assertEqual(kw["chunk_size"],64)
        self.assertFalse(kw["state_v_first"] or kw["use_exp2"])
        meta.keep_meta=[1]
        with self.assertRaises(ValueError):
            f.fused(torch,op,meta,.5,q,k,v,g,b,h)

    def test_drift_either_field(self):
        for bad in ([0,1],[1,0]):
            diffs=[[0,0]]*3+[bad]
            self.assertFalse(f.verdict(diffs,[],[])["exact"])
            with self.assertRaises(ValueError):
                f.verdict(diffs,[],[1])

    @staticmethod
    def pairs(count, saved):
        return [[dict(mode=m,wall_us=v,device_us=v,exact=[[True,True] for _ in range(4)])
                 for m in f.p.order(i) for v in [200 if m=="A" else 200-saved]]
                for i in range(count)]

    def test_timing(self):
        warm, pairs = self.pairs(2,89), self.pairs(12,89)
        def run():
            return f.verdict([[0,0]]*4,warm,pairs)
        self.assertTrue(run()["advance"])
        pairs[0][0]["exact"][3][1]=False
        self.assertFalse(run()["exact"])
        pairs=self.pairs(12,86)
        self.assertTrue(run()["exact"])
        self.assertFalse(run()["advance"])
        pairs.pop()
        with self.assertRaises(ValueError):
            run()

    def test_cli_inspect_order(self):
        with patch("sys.argv",["fla94.py","folder","0","pin","--inspect"]), \
             patch.object(f,"dataset",return_value=[]) as ds, patch("builtins.print"):
            self.assertEqual(f.main(),0)
        ds.assert_called_once_with(f.Path("folder"),"pin",0)


if __name__=="__main__":
    unittest.main()
