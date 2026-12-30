"""Fake async RPC with real read-only probe logic; no framework or device."""

import asyncio
from copy import deepcopy
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_concurrent_ranks as ranks
    import switch_ascend_probe_worker as worker
    from switch_concurrent_source import SOURCES
    from switch_trial import digest


class AsyncRanks(unittest.TestCase):
    def setUp(self):
        cfg = NS(
            parallel_config=NS(
                tensor_parallel_size=2, pipeline_parallel_size=1, data_parallel_size=1
            ),
            scheduler_config=NS(
                max_num_scheduled_tokens=None,
                max_num_seqs=4,
                max_num_batched_tokens=128,
                enable_chunked_prefill=True,
                long_prefill_token_threshold=64,
                async_scheduling=False,
            ),
            model_config=NS(max_model_len=256, enforce_eager=True),
            compilation_config=NS(cudagraph_mode="NONE"),
            speculative_config=None,
            cache_config=NS(
                enable_prefix_caching=False, kv_cache_memory_bytes=1 << 30, mamba_cache_mode="none"
            ),
        )
        self.start = dict(
            sample_sha256=digest("sample"),
            activation_sha256=digest("launch"),
            chunked_prefill=True,
            config=dict(
                tp=2,
                pp=1,
                dp=1,
                max_num_seqs=4,
                max_num_batched_tokens=128,
                max_model_len=256,
                graph=0,
                prefix_cache=0,
                mtp=0,
                prefill_chunk=64,
                kv_cache_gib=1,
            ),
        )
        self.workers = [
            NS(rank=i, model_runner=object(), vllm_config=deepcopy(cfg)) for i in range(2)
        ]
        for key, fn in (
            ("clock_domain", lambda: digest("boot")),
            ("identity", lambda w: self.coord(w.rank)),
            ("_file", lambda cls: self.pins["worker" if cls is NS else "runner"]),
        ):
            change = patch.object(worker, key, fn)
            change.start()
            self.addCleanup(change.stop)
        self.prepare("0.30.0")
        loop = asyncio.new_event_loop()
        self.handle = NS(
            engine_client=NS(vllm_config=cfg, collective_rpc=self.rpc), engine_loop=loop
        )
        started = threading.Event()
        loop.call_soon(started.set)
        thread = threading.Thread(target=loop.run_forever)
        thread.start()
        self.addCleanup(loop.close)
        self.addCleanup(thread.join)
        self.addCleanup(loop.call_soon_threadsafe, loop.stop)
        self.assertTrue(started.wait(3))

    def coord(self, i):
        return dict(rank=i, replica=0, stage=0, lane=i, world=2, device=i)

    def prepare(self, version):
        self.source = dict(
            schema="switch-completion-source/v1", version=version, sources=SOURCES[version]
        )
        self.pins = json.loads(ranks._IMAGES.read_bytes())[version]["sources"]
        rows = [
            worker.inspect_rank(w, self.start["sample_sha256"], None, "inspect")
            for w in self.workers
        ]
        self.start["ranks"] = [
            dict(
                self.coord(i),
                before_sha256=r["state_sha256"],
                activation_sha256=r["activation_sha256"],
            )
            for i, r in enumerate(rows)
        ]

    async def rpc(self, fn, *, args, timeout):
        self.assertIs(fn, worker.inspect_rank)
        self.assertIs(asyncio.get_running_loop(), self.handle.engine_loop)
        self.assertTrue(0 < timeout <= 3)
        self.assertEqual(args, (self.start["sample_sha256"], None, "inspect"))
        return [fn(w, *args) for w in reversed(self.workers)]

    def read(self, pin=None, duration=3_000_000_000):
        return ranks.read(
            self.handle, self.start, self.source, pin, time.perf_counter_ns() + duration
        )

    def test_both_images_and_patch(self):
        for version in SOURCES:
            self.prepare(version)
            for pin in (None, digest("patch")):
                for w in self.workers:
                    setattr(w, worker._QUALITY, (None, NS(active_sha256=lambda: pin)))
                a, b = self.read(pin), self.read(pin)
                seen = set()
                with patch.object(worker, "clock_domain", side_effect=AssertionError):
                    ranks.verify(a, b, self.start, self.source, pin, seen)
                    self.assertEqual(len(seen), 4)
                    with self.assertRaises(ValueError):
                        ranks.verify(a, b, self.start, self.source, pin, seen)
                for w in self.workers:
                    delattr(w, worker._QUALITY)

    def test_drift_and_reused_proofs(self):
        a, b = self.read(), self.read()
        for edit in (
            dict(pid=b["ranks"][1]["pid"] + 1),
            dict(device=0),
            dict(world=1),
            dict(rank=0),
            dict(lane=0),
            dict(clock_sha256=digest("other")),
            dict(probe_sha256=digest("foreign")),
            dict(activation_sha256=self.start["ranks"][0]["activation_sha256"]),
            dict(activation_sha256=a["ranks"][1]["activation_sha256"]),
            dict(patch_sha256=digest("unreviewed")),
        ):
            changed = deepcopy(b)
            row = changed["ranks"][1]
            row.update(edit)
            row["state_sha256"] = digest(
                {k: v for k, v in row.items() if k not in ("state_sha256", "activation_sha256")}
            )
            seen = set()
            with self.subTest(field=next(iter(edit))), self.assertRaises(ValueError):
                ranks.verify(a, changed, self.start, self.source, None, seen)
            self.assertFalse(seen)
        with self.assertRaises(ValueError):
            ranks.verify(a, dict(b, ranks=b["ranks"][:1]), self.start, self.source, None, set())

    def test_frontend_and_worker_binding(self):
        a, b = self.read(), self.read()
        other = dict(self.source, version="0.23.0", sources=SOURCES["0.23.0"])
        with self.assertRaises(ValueError):
            ranks.verify(a, b, self.start, other, None, set())
        with self.assertRaises(ValueError):
            ranks.verify(a, b, self.start, self.source, digest("absent patch"), set())
        with self.assertRaises(ValueError):
            ranks.verify(
                a,
                dict(b, policy=dict(b["policy"], scheduled_tokens=1)),
                self.start,
                self.source,
                None,
                set(),
            )
        with (
            patch.object(worker, "clock_domain", return_value=digest("new boot")),
            self.assertRaises(ValueError),
        ):
            self.read()
        self.handle.engine_client.vllm_config.scheduler_config.max_num_seqs += 1
        with self.assertRaises(ValueError):
            self.read()

    def test_deadline_and_loop(self):
        async def nested():
            self.read()

        with self.assertRaises(ValueError):
            asyncio.run_coroutine_threadsafe(nested(), self.handle.engine_loop).result(3)
        with self.assertRaises(TimeoutError):
            self.read(duration=0)
        cancelled = threading.Event()

        async def slow(*args, **kwargs):
            try:
                await asyncio.sleep(10)
            finally:
                cancelled.set()

        self.handle.engine_client.collective_rpc = slow
        with self.assertRaises(TimeoutError):
            self.read(duration=100_000_000)
        self.assertTrue(cancelled.wait(3))


if __name__ == "__main__":
    unittest.main()
