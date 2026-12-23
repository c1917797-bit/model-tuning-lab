"""CPU audit of synthetic TP4 receipts for the three-piece projection chain."""
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch as t
import flux92
import split99 as s


FIELDS = ("o", *flux92.FIELDS)
TAIL = flux92.TAIL


def pair(i):
    fields = FIELDS if i == -3 else TAIL
    order = "AB" if i == -3 or i % 2 == 0 else "BA"
    samples = {arm: dict(wall=ms, device=ms, extra=50, diff=[0] * (3 * len(fields)))
               for arm, ms in (("A", 3.0), ("B", 2.0))}
    return dict(index=i, order=order, samples=samples, failed_ranks=0)


class Route(unittest.TestCase):
    def test_owner_residual_and_native_tail(self):
        # Identical logical shards make the gather reproducible on one CPU.
        # Five tail rows deliberately preclude routing the tail to exchange.
        rank = 1
        x = t.arange(12).reshape(3, 4).bfloat16()
        rows = t.cat([x.repeat(4, 1), (x + 1).repeat(4, 1), t.arange(20).reshape(5, 4).bfloat16()])
        eye = t.eye(4).bfloat16()
        data = dict(x=rows, res=rows + 2, wd=eye, w1=None, w2=None)
        weights = dict(wo=eye, wup=eye.repeat(2, 1), wq=eye[:3])
        parts = [({}, slice(3, 6), ix) for ix in t.arange(len(rows)).split((12, 12, 5))]
        lane = NS(wait_stream=lambda other: None, wait_event=lambda event: None)
        npu = NS(current_stream=lambda: lane, stream=lambda other: nullcontext(),
                 Event=lambda: NS(record=lambda: None))
        norm = lambda y, res, *args: (y + res, None, y - res)
        proxy = NS(npu=npu, nn=t.nn, index_select=t.index_select, bfloat16=t.bfloat16,
                   empty_like=t.empty_like, add=t.add,
                   ops=NS(_C_ascend=NS(npu_add_rms_norm_bias=norm),
                          npu=NS(npu_swiglu=lambda z: z[:, :4].contiguous())))
        calls = []

        def reduce(x):
            calls.append(("sum", len(x)))
            x.mul_(4)

        def exchange(out, x):
            calls.append(("exchange", len(x)))
            out.copy_(x[3:6].repeat(4, 1))

        def gather(out, x):
            calls.append(("gather", len(x)))
            out.copy_(x.repeat(4, 1))

        dist = NS(all_reduce=reduce, all_to_all_single=exchange, all_gather_into_tensor=gather)

        def run(arm, trace):
            calls.clear()
            return s.compute(proxy, dist, rank, data, parts, weights, lane, arm, trace)[0]

        with patch.object(s.r, "WIDTH", 4):
            ref = run("A", True)
            self.assertEqual(calls, [("sum", 12), ("sum", 12), ("sum", 5)] * 2)
            for (gold, _, _), outputs in zip(parts, ref):
                gold.update(outputs)
            for trace in (True, False):
                result = run("B", trace)
                self.assertEqual(calls.count(("exchange", 12)), 4)
                self.assertEqual(calls.count(("gather", 3)), 6)
                self.assertEqual(calls.count(("sum", 5)), 2)
                self.assertEqual(len(calls), 12)
                self.assertEqual(sum(s.compare(t, parts, result, "B", trace)), 0)
                result[1]["res2"].view(t.int16)[0, 0] ^= 1
                self.assertEqual(sum(s.compare(t, parts, result, "B", trace)), 1)


class Receipts(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(pin="sealed", env={"HCCL_DETERMINISTIC": "true"})
        self.docs = [
            dict(pid=110 + rank, rank=rank, physical=rank + 2, backend="hccl",
                 torch="2.10.0+cpu", torch_npu=flux92.r.NPU, **deepcopy(self.cfg),
                 frames=[dict(step=step, pairs=[pair(i) for i in range(-3, 12)])
                         for step in (17, 35, 48, 55)])
            for rank in range(4)]

    def read(self):
        return s.inspect(self.cfg, self.docs)

    def test_complete_chain(self):
        self.assertEqual(s.FIELDS, FIELDS)
        self.assertEqual(s.TAIL, TAIL)
        result = self.read()
        self.assertTrue(result["all_exact"] and result["eligible_for_chain"])
        self.assertEqual(result["checks"], 4 * 4 * 2 * (33 + 14 * 9))
        self.assertEqual([row["pairs"] for row in result["rows"]], [12] * 4)
        self.assertEqual(result["comm_mode"], "zones")
        self.assertTrue(result["measured_tail"])
        self.assertFalse(result["formal"] or result["accuracy"] or result["model_claim"])

    def test_old_two_piece_or_missing_o(self):
        for index, count in ((0, 20), (0, 30), (1, 6), (-1, 6)):
            with self.subTest(index=index, count=count), self.assertRaises(RuntimeError):
                docs = deepcopy(self.docs)
                docs[3]["frames"][2]["pairs"][index]["samples"]["B"]["diff"] = [0] * count
                s.inspect(self.cfg, docs)

    def test_irregular_piece_o_drift_stops_all_ranks(self):
        for doc in self.docs:
            pairs = doc["frames"][0]["pairs"]
            del pairs[1:]
            pairs[0]["failed_ranks"] = 1
        self.docs[2]["frames"][0]["pairs"][0]["samples"]["B"]["diff"][2 * len(FIELDS)] = 9
        result = self.read()
        self.assertFalse(result["eligible_for_chain"] or result["all_exact"])
        self.assertEqual(result["rows"][0]["diff"]["B"], {"o": 9})
        self.assertEqual(result["rows"][0]["pairs"], 0)
        self.docs[1]["frames"][0]["pairs"][0]["failed_ranks"] = 0
        with self.assertRaises(RuntimeError):
            self.read()

    def test_last_piece_q_drift_cannot_be_hidden(self):
        last = [doc["frames"][-1]["pairs"][-1] for doc in self.docs]
        last[-1]["samples"]["A"]["diff"][-1] = 1
        with self.assertRaises(RuntimeError):
            self.read()
        for p in last:
            p["failed_ranks"] = 1
        result = self.read()
        self.assertEqual(result["rows"][-1]["diff"]["A"], {"q": 1})
        self.assertFalse(result["eligible_for_chain"] or result["all_exact"])

    def test_reject_corrupt_evidence(self):
        changes = {
            "duplicate PID": lambda d: d.update(pid=111),
            "zero PID": lambda d: d.update(pid=0),
            "boolean rank": lambda d: d.update(rank=False),
            "physical card": lambda d: d.update(physical=5),
            "pin": lambda d: d.update(pin="other"),
            "environment": lambda d: d["env"].clear(),
            "missing pair": lambda d: d["frames"][0]["pairs"].pop(),
            "order": lambda d: d["frames"][0]["pairs"][1].update(order="BA"),
            "boolean index": lambda d: d["frames"][0]["pairs"][3].update(index=False),
            "boolean rank count": lambda d: d["frames"][0]["pairs"][3].update(failed_ranks=False),
            "boolean clock": lambda d: d["frames"][0]["pairs"][3]["samples"]["A"].update(device=True),
            "wall": lambda d: d["frames"][0]["pairs"][2]["samples"]["A"].update(wall=float("nan")),
            "negative count": lambda d: d["frames"][0]["pairs"][3]["samples"]["B"].update(diff=[0] * 8 + [-1]),
        }
        for name, change in changes.items():
            with self.subTest(change=name), self.assertRaises(RuntimeError):
                docs = deepcopy(self.docs)
                change(docs[0])
                s.inspect(self.cfg, docs)

    def test_all_ranks_must_stop_exactly_at_drift(self):
        docs = deepcopy(self.docs)
        for doc in docs:
            doc["frames"][0]["pairs"].pop()
        with self.assertRaises(RuntimeError):
            s.inspect(self.cfg, docs)
        for doc in self.docs:
            doc["frames"][0]["pairs"][0]["failed_ranks"] = 1
        self.docs[0]["frames"][0]["pairs"][0]["samples"]["B"]["diff"][-1] = 1
        with self.assertRaises(RuntimeError):
            self.read()

    def test_one_slow_rank_or_higher_peak_blocks_promotion(self):
        for field, value in (("wall", 2.8), ("device", 2.8), ("extra", 51)):
            with self.subTest(field=field):
                docs = deepcopy(self.docs)
                for p in docs[3]["frames"][1]["pairs"][3:]:
                    p["samples"]["B"][field] = value
                result = s.inspect(self.cfg, docs)
                self.assertTrue(result["all_exact"])
                self.assertFalse(result["eligible_for_chain"])


if __name__ == "__main__":
    unittest.main()
