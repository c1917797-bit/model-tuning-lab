"""CPU contract checks only. No live device, plan, or speed claims."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import axis90 as axis
from axis90 import j
import test_chain32 as parent


class Replay(unittest.TestCase):
    setUpClass = classmethod(parent.Replay.setUpClass.__func__)
    prep = parent.Replay.prep

    def setUp(self):
        parent.Replay.setUp(self)
        for key in ("z","parent"):
            p = patch.object(j.base.held,key,getattr(j.base,key))
            p.start()
            self.addCleanup(p.stop)

        # A CPU transpose view shares its parent's simulated storage format.
        fmt = self.fake.get_npu_format
        self.fake.get_npu_format = lambda x: fmt(x if x._base is None else x._base)

    def engine(self):
        lib = axis.engine()
        lib.weights = lambda n: ("wo", "wup", "wq") if n == 5 else j.select37.weights(n)
        names = lib.choices("goz", axis.MODE)
        spec = lib.spec(dict.fromkeys(lib.KEYS.values(), 2), names, 5)
        table = {str(step): [spec]*4 for step, _, _ in self.geom}
        return lib, lib.configure(self.prev, self.geom, table, names, None)

    def test_formats(self):
        lib = axis.engine()
        for width, count in [(3584, 2), (4096, 3)]:
            p = lib.spec(dict.fromkeys(lib.KEYS.values(), 2), axis.NAMES, width)
            self.assertEqual(p["actual"]["C"], p["actual"]["Z"])
            self.assertEqual(p["changes"], p["packed"])
            self.assertEqual(len(p["axis"]), count)
            self.assertNotIn("wd", p["axis"])
            self.assertEqual("wq" in p["axis"], width == 4096)
        with self.assertRaises(RuntimeError):
            lib.choices("c", axis.MODE)

    def test_preflight(self):
        lib, cfg = self.engine()
        self.assertEqual(cfg["pin"], j.identity({k:v for k,v in cfg.items() if k != "pin"}))
        for step, _, n in self.geom:
            out = {}
            row = lib.kernels(cfg, self.geom, step, 0, out)[0](*self.prep(n))
            self.assertEqual(row["full"], {"C":[], "Z":[]})
            self.assertEqual(row["calls"]["C"], row["calls"]["Z"])
            self.assertEqual(out["roundtrips"], 6)
            self.assertEqual(out["logical_copy_bytes"], 2*sum(
                v["bytes"] for v in cfg["axes"][str(step)].values()))

    def test_bad_roundtrip(self):
        w = torch.randn((8, 4), dtype=torch.bfloat16)
        cast = self.fake.npu_format_cast
        def corrupt(x, target):
            y = cast(x, target)
            if target == 2:
                y.view(torch.int16)[0, 0] ^= 1
            return y
        self.fake.npu_format_cast = corrupt
        with self.assertRaisesRegex(RuntimeError, "K-major drift"):
            axis.transpose(torch, self.fake, w, cast(w, 29))

    def test_candidate_only_bit_flip_prevents_bursts(self):
        lib,cfg=self.engine()
        args=self.prep(7184)
        torch_proxy=args[0]
        linear=torch_proxy.nn.functional.linear
        def corrupt(x,w):
            y=linear(x,w)
            if not w.is_contiguous() and list(w.shape)==self.shapes["wup"]:
                y.view(torch.int16)[0,0]^=1
            return y
        torch_proxy.nn.functional.linear=corrupt
        sess=lib.session(cfg,self.geom,self.geom,0)
        with patch.object(j.m.screen.base,"burst",side_effect=AssertionError):
            row=sess.execute(*args)
        self.assertFalse(row.get("complete"))
        self.assertEqual(row["full"]["C"],[])
        self.assertIn("up",row["full"]["Z"])
        self.assertEqual(sess.passed,0)
        self.assertEqual(list(sess),self.geom)

    def test_timing_and_review(self):
        lib,cfg=self.engine()
        frames=[dict(step=s,rows=n,layer=l) for s,l,n in self.geom]
        sess=lib.session(cfg,frames,self.geom,0)
        data=[]
        for frame in sess:
            rec=sess.execute(*self.prep(frame["rows"]))
            self.assertTrue(rec["complete"])
            data.append(dict(rec,**frame))
        self.assertEqual(len(data),8)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            out=root/"results"
            out.mkdir()
            (root/"exit_code").write_text("0")
            def read():
                for rank in range(4):
                    doc=dict(rank=rank,physical=rank+2,config=cfg,frames=deepcopy(data))
                    for row in doc["frames"]:
                        note=row["chain32"]
                        note.update(rank=rank,physical=rank+2,prepared_bytes=note["logical_copy_bytes"])
                    (out/f"rank-{rank}.json").write_text(json.dumps(doc))
                with patch.object(lib.runner.tw_inputs,"private"):
                    return lib.review(out,cfg)
            summary=read()
            self.assertEqual(summary["exact_chain_checks"],2272)
            self.assertEqual(summary["comparison"],"goz_axis90_vs_goz")
            self.assertFalse(summary["formal"] or summary["q64_measured"])
            data[0]["chain32"]["roundtrips"] -= 1
            with self.assertRaisesRegex(RuntimeError, "storage mismatch"):
                read()


if __name__ == "__main__":
    unittest.main()
