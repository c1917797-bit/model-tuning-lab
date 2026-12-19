"""Queue dependencies, immutable native references and audit checks, CPU only."""
from copy import deepcopy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import preserve as probe
from test_weave import CPU, Event, Queue, inputs


class Probe(unittest.TestCase):
    def simulate(self, corrupt=False, delay=1):
        d = inputs(80)
        d.update(CPU(d).compute())
        if corrupt:
            d["down"][0, 0] += 1
        cpu = CPU(d)
        ahead = Queue(cpu)
        calls = []
        cpu.synchronize = cpu.reset_peak_memory_stats = lambda: None
        cpu.memory_allocated = lambda: 10
        cpu.max_memory_allocated = lambda: 20
        cpu.Stream = lambda: ahead
        for key in ("tensor", "long", "int32", "bfloat16", "int16", "stack", "isfinite"):
            setattr(cpu.torch, key, getattr(torch, key))

        def prefetch(w, dependency, size):
            self.assertIsNone(dependency)
            self.assertIs(cpu.active, ahead)
            self.assertEqual(size, 8)
            calls.append(next(key for key in probe.WEIGHTS if w is d[key]))
            ahead.clock += delay

        def wait(q, event):
            self.assertIs(q, cpu.active)
            self.assertIsNot(q, event.sender)
            q.clock = max(q.clock, event.time)

        def ar(y):
            if y.dtype == torch.int32:
                y.mul_(4)
            else:
                y.copy_(cpu.ar(y))

        def sync():
            now = max(q.clock for q in (cpu.main, cpu.comm, ahead))
            for q in (cpu.main, cpu.comm, ahead):
                q.clock = now

        cpu.synchronize = sync
        dist = SimpleNamespace(barrier=lambda: None, all_reduce=ar)
        with patch.object(torch.Tensor, "record_stream", lambda *a: None), \
                patch.object(Event, "synchronize", lambda self: None, create=True), \
                patch.object(Event, "elapsed_time", lambda a,b: b.time-a.time, create=True), \
                patch.object(Queue, "wait_event", wait), \
                patch.dict(sys.modules, torch_npu=SimpleNamespace(npu_prefetch=prefetch)), \
                patch.object(probe, "CAP", 8):
            result = probe.test_frame(cpu.torch, dist, d, cpu.comm, cpu.norm)
        result.update(step=17, layer=3, rows=80)
        return result, calls

    def test_prefetch_and_controls(self):
        r, calls = self.simulate()
        self.assertEqual(calls, list(probe.WEIGHTS) * (2 * (probe.N + 1)))
        summary = probe.summarize((17, 3, 80), [r] * 4)
        self.assertEqual(summary["preserve_on_native"]["median_ms_saved"], 0)
        self.assertTrue(all(v == [1]*4 for v in summary["trace_overlap_ms"].values()))
        self.assertEqual(set(r["trace"]), set(probe.ARMS))
        self.assertEqual(r["windows"]["native"], {})
        self.assertEqual(r["windows"]["weave"], {})

    def test_slow_prefetch_is_charged_to_arms(self):
        r, _ = self.simulate(delay=100)
        summary = probe.summarize((17, 3, 80), [r] * 4)
        for key in ("preserve_on_native", "preserve_on_weave"):
            self.assertLess(summary[key]["median_ms_saved"], -120)
            self.assertEqual(summary[key]["wins"], 0)

    def test_bad_reference_stops_before_prefetch(self):
        r, calls = self.simulate(corrupt=True)
        self.assertFalse(r["samples"])
        self.assertEqual(r["trace"], {"native": ["down"]})
        self.assertFalse(calls)

    def test_receipt_rejection(self):
        r, _ = self.simulate()
        for change in (
                lambda w: w["samples"][2]["values"]["weave"]["failed"].append("q"),
                lambda w: w["samples"][2]["order"].reverse(),
                lambda w: w["samples"][2]["values"]["native"].update(ms=float("nan")),
                lambda w: w["windows"]["preserve"].pop("wup"),
                lambda w: w["windows"]["weave_preserve"].update(wq=[2, 1, 0, 3]),
                lambda w: w["samples"].pop()):
            workers = [deepcopy(r) for _ in range(4)]
            change(workers[2])
            with self.assertRaises(RuntimeError):
                probe.summarize((17, 3, 80), workers)


if __name__ == "__main__":
    unittest.main()
