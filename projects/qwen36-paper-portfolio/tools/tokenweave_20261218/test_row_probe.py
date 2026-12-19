"""Fail closed on false identity, missing data and row-count errors."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch

import row_probe as probe
import tw_stream
import tw_lean
from test_weave import CPU, inputs


class TestPlacement(unittest.TestCase):
    def test_orders(self):
        for _, _, n in probe.runner.FRAMES:
            maps = {m:probe.rows(n,m) for m in probe.MODES}
            self.assertEqual(len(set(tuple(v) for v in maps.values())), 4)
            self.assertEqual(maps["identity"], list(range(n)))
            for i,j in enumerate(maps["within"]):
                self.assertEqual(i*12//n,j*12//n)
                self.assertEqual(((i+1)*12-1)//n,((j+1)*12-1)//n)
            self.assertEqual(maps["shift2"][-2:],[0,1])
            self.assertEqual(maps["quarter"][0],n//4)

    def test_counts_are_per_row(self):
        a = torch.zeros((3,4),dtype=torch.bfloat16)
        b = a.clone()
        b[0,:] = 2
        b[2,0] = -0.0
        self.assertEqual(probe.counts(torch,a,b),2)
        b[2,3] = float("nan")
        with self.assertRaises(RuntimeError):
            probe.counts(torch,a,b)

    def test_mock_chain(self):
        d = inputs(100)
        dev = CPU(d)
        outputs = tw_stream.compute(dev.torch,d,dev.ar,dev.norm,trace=True)
        d.update(outputs)
        def reduce(x):
            x.mul_(4 if x.dtype==torch.int32 else 2)
        def record(tensor, stream):
            pass
        for key in ("tensor","int32","long","stack","bfloat16","int16","isfinite"):
            setattr(dev.torch,key,getattr(torch,key))
        with patch.object(probe.base,"control",tw_stream,create=True), \
             patch.object(probe.base,"lean",tw_lean,create=True), \
             patch.object(tw_lean,"RESTORE","select"), \
             patch.object(torch.Tensor,"record_stream",record):
            f = probe.test_frame(dev.torch,SimpleNamespace(all_reduce=reduce),d,dev.comm,dev.norm)
        self.assertTrue(f["complete"])
        f.update(step=17,layer=3,rows=100)
        workers = [deepcopy(f) for i in range(4)]
        geom = (17,3,100)
        workers[-1]["samples"][2]["isolated"]["ar2"] = 2
        summary = probe.summarize(geom,workers)
        self.assertEqual(summary["placements"]["shift2"]["isolated"]["ar2"],[0,2])
        for pos, k, v in ((0,"lean_failed",["q"]),(2,"mode","within")):
            bad = deepcopy(workers)
            bad[0]["samples"][pos][k] = v
            with self.assertRaises(RuntimeError):
                probe.summarize(geom,bad)
        for pos,v in ((0,1),(1,101),(2,True)):
            bad = deepcopy(workers)
            bad[2]["samples"][pos]["changed"]["ar1"] = v
            with self.assertRaises(RuntimeError):
                probe.summarize(geom,bad)


if __name__=="__main__":
    unittest.main()
