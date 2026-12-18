"""Local-only fixture checks. No external files, transport, framework or device."""
import io
import json
from pathlib import Path
from types import SimpleNamespace as NS
import threading
import unittest
from unittest.mock import patch, Mock

import audit_probe as audit
import ppas_probe
import run_arm as run


def legacy():
    return ["python", "-m", "entry", "/model", "--host", "127.0.0.1",
            "--port", "8020", "--served-model-name", "qwen38-27b", "--max-model-len", "33280",
            "--max-num-batched-tokens", "8064", "--max-num-seqs", "32", "--tensor-parallel-size", "4",
            "--dtype", "bfloat16", "--seed", "0", "--mamba-cache-mode", "align",
            "--mamba-ssm-cache-dtype", "float32", "--gpu-memory-utilization", "0.94",
            "--enable-prefix-caching", "--enable-prompt-tokens-details", "--enable-chunked-prefill",
            "--speculative-config", '{"method":"qwen3_5_mtp","num_speculative_tokens":1}',
            "--no-async-scheduling", "--enforce-eager"]


class Offline(unittest.TestCase):
    def test_graph(self):
        plan = legacy()
        cmd = run.command(plan, 8123, 8064, "FULL_DECODE_ONLY")
        self.assertIn("--no-async-scheduling", cmd)
        self.assertNotIn("--enforce-eager", cmd)
        self.assertIn("--enable-prefix-caching", cmd)
        self.assertEqual(cmd[-2], "--compilation-config")
        self.assertEqual(json.loads(cmd[-1])["cudagraph_mode"], "FULL_DECODE_ONLY")
        self.assertEqual(plan, legacy())
        plan.remove("--enable-prefix-caching")
        with self.assertRaises(ValueError):
            run.command(plan, 8123, 8064, "FULL_DECODE_ONLY")

    def test_cap_4096(self):
        class Scheduler:
            @staticmethod
            def _mamba_block_aligned_split(r, n, local=0, external=0):
                return n if r.request_id == "d" else n//896*896
        req = lambda i, t: NS(request_id=i, num_prompt_tokens=32768, num_computed_tokens=t)
        d, q, w = req("d", 32768), req("q", 16128), req("w", 0)
        s = Scheduler()
        vars(s).update(running=[d, q], waiting=[w], skipped_waiting=[], connector=None, ec_connector=None,
                       max_num_scheduled_tokens=4096, num_spec_tokens=1, need_mamba_block_aligned_split=True,
                       cache_config=NS(block_size=896, enable_prefix_caching=True),
                       parallel_config=NS(tensor_parallel_size=4),
                       scheduler_config=NS(enable_chunked_prefill=True))

        def native(sched):
            f = sched._mamba_block_aligned_split
            return NS(num_scheduled_tokens={"d": f(d, 2), "q": f(q, 4094)})
        trace = io.StringIO()
        out = ppas_probe.run_step(s, native, trace, expected=4096, cap=2688)
        self.assertEqual(out.num_scheduled_tokens, {"d": 2, "q": 2688})
        self.assertEqual(json.loads(trace.getvalue())["admitted"], 1)

    def test_barrier(self):
        lock = threading.Lock()
        starts = []

        def call(base, key, alias, prompt, root, deadline, barrier=None):
            if barrier:
                barrier.wait(timeout=10)
            with lock:
                starts.append(key)
            return {"ok": True, "key": key}
        from unittest.mock import MagicMock
        wire = NS(Deadline=lambda end, budget: NS(remaining=lambda: 10), request_case=call, Metrics=MagicMock())
        with (patch.object(audit, "load_transport", return_value=(wire, None)),
              patch.object(Path, "mkdir"), patch.object(run, "write") as writer):
            run.collect("mock", list(range(34)), Path("virtual"), 1200)
        wire.Metrics.return_value.__enter__.assert_called_once()
        wire.Metrics.return_value.__exit__.assert_called_once()
        self.assertEqual(starts[:2], run.KEYS[:2])
        self.assertEqual(sorted(starts[2:]), run.KEYS[2:])
        data = writer.call_args.args[1]
        self.assertTrue(data["diagnostic_only"])
        self.assertEqual(len(data["measured"]), 32)
        self.assertGreater(data["release_ns"], 0)

    def test_stage_partition(self):
        frames = [(1, 8064, 0, 0), (0, 0, 1, 2), (1, 512, 0, 0), (0, 0, 1, 2)]
        frames += [(1, 8064, 0, 0), (1, 524416, 15, 30), (0, 0, 32, 64)]
        text = "FULL_DECODE_ONLY graph capture\n" + "\n".join(
            f"Iteration({i}): {n} context requests, {c} context tokens, {b} generation requests, "
            f"{q} generation tokens, iteration elapsed time: 100.0 ms"
            for i, (n, c, b, q) in enumerate(frames))
        with patch.object(Path, "read_text", side_effect=[text, ""]):
            s = audit.stage_times(Path("virtual"), .31)
        self.assertEqual((s["full_decode_steps"], s["context_steps"]), (1, 2))
        self.assertAlmostEqual(s["outside_steps_s"], .01)
        small = text.replace("8064", "3584").replace("524416", "528896")
        with patch.object(Path, "read_text", side_effect=[small, ""]):
            s = audit.stage_times(Path("virtual"), .31, [29184, 32256])
        self.assertEqual(s["measured_steps"], 3)
        with (patch.object(Path, "read_text", side_effect=[small, ""]),
              self.assertRaises(ValueError)):
            audit.stage_times(Path("virtual"), .31, [29184, 32255])
        with (patch.object(Path, "read_text", side_effect=[text.replace("524416", "524417"), ""]),
              self.assertRaises(ValueError)):
            audit.stage_times(Path("virtual"), .31)

    def test_diagnostic_only(self):
        a = dict(wall_s=120, output_tok_s=16384/120, warm_apc=[0, 32256], ttft_ms=31,
                 tpot_ms=9, e2e_ms=99, graph_mode_logged=True, capture_reported=True)
        b = dict(a, wall_s=110, output_tok_s=16384/110)
        p = dict(base_env_sha="same", ceiling=8064, pins=run.PINS)
        x = [{"request_sha256": str(i), "ids": [i]*512} for i in range(34)]
        y = x[:-1] + [dict(x[-1], ids=[33]*511+[42])]
        r = audit.compare((a, p, x), (b, p, y))
        self.assertFalse(r["formal_comparison"])
        self.assertEqual(r["exact_streams"], 33)
        self.assertEqual(r["first_differences"][0]["first_difference"], 512)
        with self.assertRaises(ValueError):
            audit.compare((a, p, x), (b, dict(p, ceiling=4096), y))


if __name__ == "__main__":
    unittest.main()
