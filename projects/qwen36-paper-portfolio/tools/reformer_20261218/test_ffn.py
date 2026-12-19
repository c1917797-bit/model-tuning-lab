"""CPU contract checks only. The mocked queues have no NPU timing significance."""
import inspect
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import ffn_replay as run
from ffn_replay import ffn_flow, tw_stream
from ffn_audit import summarize
from test_weave import CPU, Event, check_bits, inputs


class Flow(unittest.TestCase):
    def test_driver_requires_real_reference(self):
        d = inputs(80)
        d.update(CPU(d).compute())
        cpu = CPU(d)
        cpu.synchronize = cpu.reset_peak_memory_stats = lambda: None
        cpu.memory_allocated = lambda: 10
        cpu.max_memory_allocated = lambda: 20
        for key in ("tensor", "long", "int32", "bfloat16", "int16", "stack", "isfinite"):
            setattr(cpu.torch, key, getattr(torch, key))
        def all_reduce(y):
            y.mul_(4 if y.dtype == torch.int32 else 2)
        dist = SimpleNamespace(barrier=lambda: None, all_reduce=all_reduce)
        with patch.object(torch.Tensor, "record_stream", lambda *a: None), \
                patch.object(Event, "synchronize", lambda self: None, create=True), \
                patch.object(Event, "elapsed_time", lambda a,b: b.time-a.time, create=True), \
                patch.object(run, "CAP", 13):
            result = run.test_frame(cpu.torch, dist, d, cpu.comm, cpu.norm)
            self.assertTrue(result["complete"])
            self.assertEqual(len(result["samples"]), 10)
            self.assertEqual(set(result["memory"]), set(run.ARMS))
            d["up"][0, 0] += 1
            result = run.test_frame(cpu.torch, dist, d, cpu.comm, cpu.norm)
            self.assertEqual(result["trace"], {"native": ["up"]})
            self.assertFalse(result["samples"])

    def test_only_ffn_changed(self):
        src = inspect.getsource(ffn_flow.compute)
        orig = inspect.getsource(tw_stream.compute)
        self.assertEqual(run.sha(tw_stream.__file__), run.STREAM_SHA)
        self.assertEqual(tw_stream.FIELDS, ffn_flow.FIELDS)
        start = src.index("        if cap is None:")
        end = src.index('        mark(f"mlp.{i}.end")')
        part = src[start:end].split("        else:")[0].splitlines()[1:]
        src = src[:start] + "".join(line[4:] + "\n" for line in part) + src[end:]
        src = src.replace(",\n            cap=1536,checkpoint=None", "")
        src = src.replace("    if checkpoint is not None:\n        checkpoint()\n", "")
        self.assertEqual(src, orig)

    def test_four_arms_trace_and_timed(self):
        d = inputs(80)
        ref = CPU(d).compute()
        for split in (False, True):
            order = tw_stream.indices(torch, "cpu", 80, 48) if split else None
            for trace in (False, True):
                for cap in (None, 13, 16, 200):
                    with self.subTest(split=split, cap=cap, trace=trace):
                        cpu = CPU(d)
                        hits = []
                        with patch.object(torch.Tensor, "record_stream", lambda *a: None):
                            got = ffn_flow.compute(cpu.torch, d, cpu.ar, cpu.norm, order, 48,
                                                   cpu.comm if split else None, trace, cap=cap,
                                                   checkpoint=lambda: hits.append(True))
                        self.assertEqual(hits, [True])
                        self.assertEqual(set(got), set(tw_stream.FIELDS if trace else run.OUTPUTS))
                        check_bits(self, got, ref)
                        sizes = [size for op, _, size in cpu.calls if op == "ar"]
                        self.assertEqual(sizes, [48, 32, 48, 32] if split else [80, 80])
                        if cap:
                            widths = [size for op, _, size in cpu.calls if op == "wup"]
                            self.assertLessEqual(max(widths), cap)
                            self.assertEqual(sum(widths), 80)

    def test_finite_and_bitwise(self):
        val = torch.tensor([1., 0.], dtype=torch.bfloat16)
        ref = {"q": val}
        self.assertEqual(run.failed(torch, {"q": val.clone()}, ref, ("q",)), [])
        for x in (-0., float("inf"), float("nan")):
            z = torch.tensor([1., x], dtype=torch.bfloat16)
            self.assertEqual(run.failed(torch, {"q": z}, ref, ("q",)), ["q"])
            if x != 0:
                self.assertEqual(run.failed(torch, {"q": z}, {"q": z}, ("q",)), ["q"])
        with self.assertRaises(RuntimeError):
            run.failed(torch, {}, ref, ("q",))

    def test_invalid_cap(self):
        d = inputs(80)
        for cap in (0, -1, True):
            with self.assertRaises(ValueError):
                ffn_flow.blocked(CPU(d).torch, d["res"], d, cap, False)


class Audit(unittest.TestCase):
    @staticmethod
    def receipt(rank):
        rows = []
        for i in range(run.PAIRS + run.WARM):
            times = dict(native=10, blocks=11, weave=9, weave_blocks=8)
            values = {a: dict(ms=(100 if i < run.WARM else times[a]) + rank,
                              failed=[], base=100, peak=times[a] * 100) for a in run.ARMS}
            rows.append(dict(values=values, order=run.sequence(i)))
        return dict(step=17, layer=3, rows=7184, cut=3600, complete=True, samples=rows,
                    memory={a: dict(through_ffn=70, base=100, peak=90, failed=[]) for a in run.ARMS},
                    trace={a: [] for a in run.ARMS})

    def test_max_rank_and_exclusions(self):
        for pos in range(4):
            self.assertEqual(sorted(run.sequence(i)[pos] for i in range(2, 10)), sorted(run.ARMS * 2))
        summary = summarize(run.FRAMES[0], [self.receipt(i) for i in range(4)])
        self.assertEqual(summary["arms"]["weave"]["median_ms"], 12)
        self.assertEqual(summary["blocks_on_weave"]["wins"], 8)
        self.assertEqual(summary["blocks_on_weave"]["peak_bytes_saved"], 100)

    def test_reject_incomplete_numerical_and_resource_data(self):
        for change in (
                lambda a: a["trace"]["native"].append("up"),
                lambda a: a["samples"][2]["values"]["weave_blocks"]["failed"].append("q"),
                lambda a: a["samples"][1]["values"]["weave"].update(ms=float("nan")),
                lambda a: a["samples"][6]["order"].reverse(),
                lambda a: a["samples"].pop(),
                lambda a: a["memory"]["weave"].update(through_ffn=1000),
                lambda a: a.update(rows=7200)):
            workers = [self.receipt(i) for i in range(4)]
            change(workers[2])
            with self.assertRaises(RuntimeError):
                summarize(run.FRAMES[0], workers)


if __name__ == "__main__":
    unittest.main()
