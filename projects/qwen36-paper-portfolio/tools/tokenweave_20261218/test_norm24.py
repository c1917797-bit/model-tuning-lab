"""Contract tests with tiny CPU feature widths; no NPU timings or service claims."""
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import norm24 as n24
import test_xy23 as fixture
from test_weave import CPU, Event, inputs


class Shards(unittest.TestCase):
    def test_tp_order_and_reject_drift(self):
        data = bytearray()
        header,keys,pins = {},{},{}
        for i,k in enumerate(("b","a")):
            name = f"model.language_model.layers.4.linear_attn.in_proj_{k}.weight"
            keys[name] = "test.safetensors"
            raw = b"".join(bytes([j+48*i])*10240 for j in range(48))
            pins[k] = sha256(raw).hexdigest()
            header[name] = dict(data_offsets=[len(data),len(data)+len(raw)],
                                shape=[48,5120],dtype="BF16")
            data.extend(raw)
        with TemporaryDirectory() as work:
            root = Path(work)
            index = json.dumps(dict(weight_map=keys)).encode()
            (root/"model.safetensors.index.json").write_bytes(index)
            path = root/"test.safetensors"
            raw = json.dumps(header).encode()
            path.write_bytes(len(raw).to_bytes(8,"little")+raw+data)
            with patch.multiple(n24,MODEL=root,INDEX=sha256(index).hexdigest(),PINS={4:pins}):
                weights = n24.load_weights()
                for rank,v in enumerate(weights[4]):
                    self.assertEqual(len(v),24*5120*2)
                    self.assertEqual(list(v[::10240]),[i+rank*12 for i in [*range(12),*range(48,60)]])
                with path.open("r+b") as f:
                    f.seek(-1,2)
                    f.write(b"x")
                with self.assertRaisesRegex(RuntimeError,"weight drift"):
                    n24.load_weights()
                (root/"model.safetensors.index.json").write_bytes(index+b" ")
                with self.assertRaisesRegex(RuntimeError,"index drift"):
                    n24.load_weights()


class Propagation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Selection.setUpClass.__func__(cls)

    def setUp(self):
        fixture.Selection.setUp(self)
        for p in (patch.dict(os.environ,Q38_BA_FMT="2"),
                  patch.object(n24,"load_weights",return_value={i:[bytes([r]) for r in range(4)]
                                                                for i in (4,20)})):
            p.start()
            self.addCleanup(p.stop)

    def test_plan_and_audit(self):
        cfg,_ = n24.plan(None)
        for _,_,n in n24.FRAMES:
            desc = cfg["layouts"][str(n)]
            self.assertEqual(desc["A"],desc["B"])
            ba = n in (7184,7722)
            self.assertEqual(desc["fields"],["res2","norm2","q"]+(["ba"] if ba else []))
            self.assertEqual(desc["logical_bytes_avoided_per_rank"],n*4*(5096 if ba else 10240))
        with patch.dict(os.environ,Q38_BA_FMT="29"):
            self.assertNotEqual(n24.plan(None)[0]["pin"],cfg["pin"])
        with patch.dict(os.environ,Q38_BA_FMT=""):
            with self.assertRaisesRegex(RuntimeError,"Q38_BA_FMT"):
                n24.plan(None)
        folder = self.stack.parent/"norm24-owner"
        out = folder/"results"
        out.mkdir(parents=True,mode=0o700)
        (folder/"exit_code").write_text("0")
        frames = [fixture.Selection.mock_workers(self,g,cfg["layouts"][str(g[2])]) for g in n24.FRAMES]
        for rank in range(4):
            doc = dict(config=cfg,rank=rank,physical=rank+2,frames=[w[rank] for w in frames])
            (out/f"rank-{rank}.json").write_text(json.dumps(doc))
        with patch.object(n24.runner.tw_inputs,"private"):
            result = n24.audit(None,out,cfg["pin"])
        self.assertEqual(result["exact_output_checks"],2240)
        self.assertEqual(result["ba_reconstruction_checks"],320)
        self.assertFalse(any(result[k] for k in ("online_policy_changed","model_claim","holdout_complete")))

    def probe(self,n,corrupt=False):
        d = inputs(n)
        cpu = CPU(d)
        t = cpu.torch
        for k in ("long","tensor","int32","int16","bfloat16","isfinite","stack"):
            setattr(t,k,getattr(torch,k))
        d.update(self.f.control.compute(t,d,cpu.ar,cpu.norm))
        cpu.synchronize = cpu.reset_peak_memory_stats = lambda:None
        cpu.memory_allocated = lambda:100
        cpu.max_memory_allocated = lambda:400
        gdn = n in (7184,7722)
        weight = torch.arange(24*4,dtype=torch.float).reshape(24,4).bfloat16()
        counts = []
        active = False
        def linear(x,w):
            if w is not weight:
                return cpu.linear(x,w)
            self.assertTrue(gdn)
            self.assertEqual(x.shape,(n,4))
            val = torch.nn.functional.linear(x.float(),w.float()).bfloat16()
            if active and corrupt and len(counts)==2:
                val.view(torch.int16)[0,0]^=1
            return val
        def select(x,dim,ids):
            if active and len(ids)==n:
                counts[-1].append(x.shape[-1])
            return torch.index_select(x,dim,ids)
        t.nn.functional.linear = linear
        t.index_select = select
        dist = SimpleNamespace(all_reduce=lambda x:x.mul_(4 if x.dtype==torch.int32 else 2),
                               barrier=lambda:None,get_rank=lambda:0)
        original = n24.base.burst
        def burst(*args):
            nonlocal active
            active = True
            counts.append([])
            result = original(*args)
            active = False
            return result
        with patch.object(Event,"synchronize",lambda self:None,create=True), \
                patch.object(Event,"elapsed_time",lambda self,e:e.time-self.time,create=True), \
                patch.object(n24.base,"burst",burst), \
                patch.object(n24,"device_weight",return_value=weight) as w:
            row = n24.test_frame(t,dist,d,cpu.comm,cpu.norm)
        self.assertEqual(w.call_count,int(gdn))
        self.assertEqual(counts[:2],[[4,5]*6,([5,24] if gdn else [5])*6])
        if corrupt:
            self.assertNotIn("complete",row)
            self.assertFalse(row["samples"])
            self.assertEqual(row["trace"]["B"]["failed"],[["ba"]]*6)
        else:
            self.assertTrue(row["complete"])
            self.assertEqual(len(counts),30)

    def test_boundary_and_operation_widths(self):
        for _,_,n in n24.FRAMES:
            with self.subTest(rows=n):
                self.probe(n)

    def test_bit_flip_rejects_gdn_before_timing(self):
        self.probe(7184,True)


if __name__=="__main__":
    unittest.main()
