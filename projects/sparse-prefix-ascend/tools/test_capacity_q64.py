"""Device-free checks for Q64 capacity diagnostics."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import capacity_q64 as q


class Capacity(unittest.TestCase):
    def test_limit_and_pinned_client(self):
        run = NS(command=Mock(return_value=["--max-model-len", "33280", "--max-num-seqs", "32"]))
        self.assertEqual(q.command(run, [], 7000, 8064)[1], "66048")
        run.command.assert_called_once_with([], 7000, 8064, "FULL_DECODE_ONLY")
        wire, reader = NS(INPUT=32768, OUTPUT=512, SSE_LINE_MAX=262144, SSE_FILE_MAX=8388608), NS(INPUT=32768)
        wire.request_body = lambda name, ids: json.dumps(dict(
            model=name, prompt=ids, temperature=0, top_p=1, seed=0, n=1, min_tokens=512,
            max_tokens=512, ignore_eos=True, stream=True, return_token_ids=True,
            stream_options={"include_usage": True}))
        q.adapt(wire, reader, "q", [[1], [2], [3]])
        self.assertEqual((wire.INPUT, reader.INPUT), (65536, 65536))
        self.assertEqual((wire.SSE_LINE_MAX, wire.SSE_FILE_MAX), (1048576, 8388608))
        with self.assertRaises(ValueError):
            q.adapt(wire, reader, "q", [[1]]*3)

    def test_metrics_and_missing_counter(self):
        text = ('vllm:num_requests_running{engine="0",model_name="qwen38-27b"} 12.0\n'
                'vllm:num_requests_waiting{engine="0"} 20\nvllm:kv_cache_usage_perc 0.969\n'
                'vllm:num_preemptions_total{engine="0"} 3.0\n')
        samples = [dict(phase="before", ns=1, values={"num_preemptions_total": 1}),
                   dict(phase="during", ns=2, values=q.parse_metrics(text)),
                   dict(phase="after", ns=3, values={"num_preemptions_total": 3})]
        result = q.pressure(samples)
        self.assertEqual((result["running_peak_sampled"], result["waiting_peak_sampled"]), (12, 20))
        self.assertEqual(result["preemptions"], 2)
        samples[0]["values"].clear()
        self.assertIsNone(q.pressure(samples)["preemptions"])

    def test_no_full_width_required(self):
        parts = [(1, 65536, 0, 0), (0, 0, 1, 2)] * 2
        parts += [(2, 65536, 0, 0), (0, 0, 7, 14), (3, 69536, 2, 4)]
        text = "FULL_DECODE_ONLY graph capture\n" + "\n".join(
            f"Iteration({i}): {n} context requests, {c} context tokens, {b} generation requests, "
            f"{q2} generation tokens, iteration elapsed time: 12.0 ms"
            for i, (n, c, b, q2) in enumerate(parts))
        stats = q.geometry(text, 131072)
        self.assertEqual(stats["full_mtp1_ticks"], 0)
        self.assertEqual(stats["peak_generation_requests"], 7)
        self.assertEqual(stats["excess_context_rows"], 4000)
        with self.assertRaises(ValueError):
            q.geometry(text.replace("Iteration(2)", "Iteration(7)"), 131072)

    def test_simultaneous_burst(self):
        starts = []
        run = NS(KEYS=list(range(34)), ALIAS="q", write=Mock())
        def case(base, key, model, ids, output, deadline, barrier=None):
            if barrier:
                barrier.wait(timeout=10)
            starts.append(key)
            return {"ok": True}
        wire = NS(request_case=case, Deadline=lambda *args: NS(remaining=lambda: 10))
        with patch.object(Path, "mkdir"), patch.object(q, "watch"), patch.object(q.time, "sleep"):
            q.collect(run, wire, run.KEYS, 7000, Path("mock"), 1800)
        self.assertEqual(starts[:2], [0, 1])
        self.assertEqual(sorted(starts[2:]), list(range(2, 34)))
        result = run.write.call_args.args[1]
        self.assertIn("release_ns", result)
        self.assertEqual(len(result["measured"]), 32)


if __name__ == "__main__":
    unittest.main()
