"""CPU protocol checks with simulated TP collectives. No NPU timing."""
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch as t
import flux92 as s


class Route(unittest.TestCase):
    def setUp(self):
        self.items = []
        self.params = dict(wup=t.randn(8,4).bfloat16(), wq=t.randn(5,4).bfloat16())
        self.d = dict(self.params, wd=t.randn(4,4).bfloat16(), w1=None, w2=None)
        for i in range(2):
            x = t.arange(48).reshape(12,4).bfloat16() + i
            self.items.append((dict(o=x, res=x*2), slice(3,6)))

    def test_shard_flow(self):
        def norm(y, res, *args):
            return y+res, None, y-res

        def mm(x, weight, name, size, **kwargs):
            self.assertEqual(size, 4)
            self.assertEqual(name, "comm")
            self.assertEqual(kwargs, dict(gather_index=0, gather_output=True, comm_turn=0, comm_mode="aiv"))
            full = x.repeat(4, 1)
            return full @ weight, full

        def allgather(out, value):
            out.copy_(value.repeat(4, 1))

        dist = NS(all_reduce=lambda x:None, all_gather_into_tensor=allgather)
        proxy = NS(nn=t.nn, ops=NS(_C_ascend=NS(npu_add_rms_norm_bias=norm),
                                   npu=NS(npu_swiglu=lambda z:z[:,:4].contiguous())))
        for data, sl in self.items:
            for k, x in data.items():
                data[k] = x[:3].repeat(4,1)

        def invoke(arm, trace=True):
            inp = [data["o"].clone() for data, _ in self.items]
            return s.compute(proxy, dist, 1, self.d, self.items, inp, self.params, "comm", mm, arm, trace)

        with patch.object(s, "MODE", "aiv"), patch.object(s.e, "exchange", lambda _, d, x, r:x[3:6]):
            for (data, _), vals in zip(self.items, invoke("A")):
                data.update(vals)
            for trace in [True, False]:
                result = invoke("B", trace)
                self.assertEqual(sum(s.compare(t, self.items, result, "B", trace)), 0)
                result[1]["res2"].view(t.int16)[0,0] ^= 1
                self.assertEqual(sum(s.compare(t, self.items, result, "B", trace)), 1)


class Receipts(unittest.TestCase):
    def setUp(self):
        def pair(i):
            return dict(index=i, order="AB" if i==-3 else s.c.order(i), failed_ranks=0,
                        samples={a:dict(wall=v, device=v, extra=50, diff=[0]*(20 if i==-3 else 6))
                                 for a,v in (("A",3),("B",2))})
        self.cfg = dict(pin="sealed", env={})
        self.docs = [dict(pid=r+111, rank=r, physical=2+r, backend="hccl", torch="2.10.0+cpu",
                          torch_npu=s.r.NPU, frames=[dict(step=h,pairs=[pair(i) for i in range(-3,12)])
                                                     for h in s.c.STEPS], **self.cfg)
                     for r in range(4)]

    def read(self):
        return s.inspect(self.cfg, self.docs)

    def test_good(self):
        a = self.read()
        self.assertTrue(a["eligible_for_chain"] and a["all_exact"])
        self.assertEqual(a["checks"], 16*2*(20+14*6))
        self.assertFalse(a["formal"] or a["measured_tail"] or a["model_claim"])

    def test_collective_fail(self):
        for d in self.docs:
            frame = d["frames"][0]
            frame["pairs"] = frame["pairs"][:1]
            frame["pairs"][0]["failed_ranks"] = 1
        self.docs[1]["frames"][0]["pairs"][0]["samples"]["B"]["diff"][3] = 9
        result = self.read()
        self.assertFalse(result["eligible_for_chain"] or result["all_exact"])
        self.assertEqual(result["rows"][0]["diff"]["B"], {"up":9})
        self.docs[0]["frames"][0]["pairs"][0]["failed_ranks"] = 0
        with self.assertRaises(Exception):
            self.read()

    def test_bad_owner_and_partial(self):
        for change in (lambda d:d.update(rank=3), lambda d:d["frames"][0]["pairs"].pop(),
                       lambda d:d["frames"][0]["pairs"][2].update(order="AB"),
                       lambda d:d["frames"][0]["pairs"][1]["samples"]["A"].update(wall=0)):
            docs = deepcopy(self.docs)
            change(docs[0])
            with self.assertRaises(Exception):
                s.inspect(self.cfg, docs)

    def test_insufficient_speed(self):
        for doc in self.docs:
            for p in doc["frames"][2]["pairs"]:
                p["samples"]["B"]["device"]=2.8
        self.assertFalse(self.read()["eligible_for_chain"])


if __name__ == "__main__":
    unittest.main()
