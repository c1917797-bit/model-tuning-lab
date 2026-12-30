"""Cross the real collective_rpc bridge, runner hooks and CSV parser, no model or device."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
from threading import Barrier
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_ascend_profile as live
    import switch_ascend_profile_worker as backend
    import switch_cycle_profile as bridge
    import switch_reprofile as rp

digest = live.digest
IDENTITY = digest("local synthetic model fixture")
CFG = dict(
    graph=0,
    kv_cache_gib=1,
    tp=2,
    dp=1,
    pp=1,
    prefix_cache=1,
    max_num_seqs=4,
    max_num_batched_tokens=1024,
    max_model_len=512,
    prefill_chunk=64,
    mtp=0,
    chunked_prefill=True,
)


class Capture:
    def __init__(self, path, owner):
        self.owner, self.path, self.steps = owner, Path(path), 0
        self.rank = int(self.path.name.split("-")[-1])

    def __enter__(self):
        self.owner.started.add(self.rank)
        if self.owner.fault == "partial" and self.rank == 1:
            raise RuntimeError("export startup")
        return self

    def step(self):
        self.steps += 1

    def __exit__(self, *exc):
        self.owner.stopped.add(self.rank)
        rows = ["Device_id,Kernel Name,Kernel Type,Start Time(ns),Duration(ns),synthetic"]
        for t in self.owner.events[self.rank]:
            if self.owner.fault == "clock":
                t = 42
            rows.append(f"{self.rank},MatMul,AI_CORE,{t},1,true")
        self.path.joinpath("kernel_details.csv").write_text("\n".join(rows))
        if self.owner.fault == "extra":
            self.path.joinpath("kernel_details_1.csv").write_text("\n".join(rows))


class Runner:
    def __init__(self, engine, rank):
        self.engine, self.rank = engine, rank

    def execute_model(self, schedule):
        self.engine.barrier.wait(timeout=2)
        if self.rank in self.engine.started:
            self.engine.events[self.rank].append(time.perf_counter_ns())
        time.sleep(0.001)

    def sample_tokens(self, grammar_output):
        return [1]


class Worker(NS):
    pass


class Engine:
    def __init__(self, fault):
        self.fault = fault
        self.pending = {}
        self.started, self.stopped, self.aborts = set(), set(), []
        self.events = [[], []]
        self.barrier = Barrier(2)
        self.members = []
        self.resets = 0
        for rank in range(2):
            spec = NS(
                parallel_config=NS(
                    tensor_parallel_size=2, pipeline_parallel_size=1, data_parallel_size=1
                ),
                scheduler_config=NS(
                    max_num_seqs=4,
                    max_num_batched_tokens=1024,
                    enable_chunked_prefill=True,
                    long_prefill_token_threshold=CFG["prefill_chunk"],
                    async_scheduling=False,
                ),
                model_config=NS(max_model_len=512, enforce_eager=True),
                compilation_config=NS(cudagraph_mode=NS(name="NONE")),
                cache_config=NS(
                    enable_prefix_caching=True,
                    kv_cache_memory_bytes=1 << 30,
                    mamba_cache_mode="none",
                ),
                speculative_config=None,
            )
            self.members.append(
                Worker(rank=rank, model_runner=Runner(self, rank), vllm_config=spec)
            )
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.closed = False

    def close(self):
        self.pool.shutdown()
        self.closed = True
        return self.fault != "release"

    def collective_rpc(self, method, *, timeout, args):
        return [method(NS(worker=w), *args) for w in self.members]

    def has_unfinished_requests(self):
        return bool(self.pending)

    def reset_prefix_cache(self):
        self.resets += 1
        return True

    def sampling_factory(self, **kw):
        return NS(**kw)

    def add_request(self, rid, prompt, params):
        self.pending[rid] = (prompt["prompt_token_ids"], params.max_tokens)
        self.n = 0
        return rid + "-1234ad29"

    def abort_request(self, keys):
        if type(keys) is not list:
            raise TypeError("expected list of request IDs")
        for k in keys:
            self.aborts.append(k)
            self.pending.pop(k)

    def step(self):
        fresh = (
            [
                NS(req_id=k + "-1234ad29", num_computed_tokens=0, prompt_token_ids=v)
                for k, (v, _) in self.pending.items()
            ]
            if self.n == 0
            else []
        )
        counts = {
            k + "-1234ad29": len(v) if not self.n else 1 for k, (v, _) in self.pending.items()
        }
        if self.fault == "mixed" and self.started and self.n:
            counts = {k: 2 for k in counts}
        dispatch = NS(
            scheduled_new_reqs=fresh,
            num_scheduled_tokens=counts,
            scheduled_spec_decode_tokens={},
            total_num_scheduled_tokens=sum(counts.values()),
        )
        calls = [self.pool.submit(w.model_runner.execute_model, dispatch) for w in self.members]
        for c in calls:
            c.result()
        for w in self.members:
            w.model_runner.sample_tokens(None)
        self.n += 1
        items = []
        for k, (v, n) in list(self.pending.items()):
            items.append(
                NS(
                    request_id=k,
                    prompt_token_ids=v,
                    finished=n == self.n,
                    outputs=[NS(token_ids=[1] * self.n)],
                )
            )
            if n == self.n:
                self.pending.pop(k)
        return items


class Profiling(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        env = patch.object(sys, "path", [SCRIPTS, *sys.path])
        env.start()
        self.addCleanup(env.stop)

    def collect(self, fault=None):
        engine = self.engine = Engine(fault)
        self.addCleanup(engine.pool.shutdown)
        if fault == "conflict":
            engine.members[1]._mst_switch_rank_probe_v1 = object()
        if fault == "threshold":
            engine.members[1].vllm_config.scheduler_config.long_prefill_token_threshold += 1
        run = fault or "normal"
        sessions = []

        def session(name, settings):
            from switch_ascend_probe_worker import _file

            result = live.Session(
                name,
                settings,
                launch=lambda: engine,
                close=lambda e: e.close(),
                inspect=lambda e: dict(settings=CFG, identity_sha256=IDENTITY),
                prompts=[[5, 6, 7], [9, 4, 1]],
                worker_pins=dict(
                    worker=_file(Worker),
                    runner=digest("stale") if fault == "source" else _file(Runner),
                ),
            )
            sessions.append(result)
            return result

        callbacks = bridge.bind(session, run_id=run, identity_sha256=IDENTITY, expected_ranks=2)
        self.assertEqual(sessions, [])
        profiler = NS(
            ProfilerActivity=NS(CPU=1, NPU=2),
            tensorboard_trace_handler=lambda f, **kw: f,
            profile=lambda **kw: Capture(kw["on_trace_ready"], engine),
        )
        with (
            patch.object(backend, "_clock", return_value=digest("fixture clock")),
            # Use one high-resolution test clock on Windows, where wall time can be coarse.
            patch.object(
                backend,
                "time",
                NS(
                    time_ns=time.perf_counter_ns,
                    perf_counter_ns=time.perf_counter_ns,
                    monotonic_ns=time.monotonic_ns,
                ),
            ),
            patch.object(
                backend, "_backend", return_value=(NS(synchronize=lambda: None), profiler)
            ),
            patch.object(
                backend,
                "_identity",
                side_effect=lambda w: dict(rank=w.rank, world=2, device=w.rank, replica=0),
            ),
            patch.object(live, "_sampling", side_effect=AssertionError),
        ):
            with callbacks["profile_activation"](CFG) as proof:
                record = rp.collect(
                    self.base / run,
                    run_id=run,
                    identity_sha256=IDENTITY,
                    treatment_sha256=digest(CFG),
                    expected_ranks=2,
                    step=callbacks["profile_step"],
                    capture=callbacks["profile_capture"],
                )
            self.assertTrue(proof["released"])
            self.clean()
            return record

    def clean(self):
        e = self.engine
        self.assertTrue(e.closed)
        self.assertEqual(e.started, e.stopped)
        for w in e.members:
            self.assertFalse(hasattr(w, backend._ATTR))
            self.assertNotIn("execute_model", vars(w.model_runner))
            self.assertNotIn("sample_tokens", vars(w.model_runner))

    def test_preheat_capture_and_rank_local_export_replayed_by_original_analyzer(self):
        result = self.collect()
        self.assertEqual(result["status"], "collected", result)
        self.assertEqual(result, rp._read(self.base / "normal"))
        self.assertTrue(result["profile"]["synthetic"])
        self.assertEqual(self.engine.started, {0, 1})
        self.assertEqual(self.engine.resets, 1)
        self.assertEqual([len(x) for x in self.engine.events], [5, 5])
        self.assertEqual(len(self.engine.aborts), 2)
        self.assertEqual([rows[0]["tokens"] for rows in result["windows"]], [6, 2, 6, 2, 2, 2, 2])

    def test_clock_duplicate_export_partial_start_and_mixed_decode_fail_closed(self):
        for fault, stage in (
            ("clock", "export"),
            ("extra", "export"),
            ("partial", "start"),
            ("mixed", "decode"),
        ):
            with self.subTest(fault=fault):
                result = self.collect(fault)
                self.assertEqual(
                    (result["status"], result["stage"], result["error_type"]),
                    ("failed", stage, "ValueError"),
                )

    def test_failed_release_is_not_rolled_forward(self):
        with self.assertRaisesRegex(ValueError, "did not close"):
            self.collect("release")
        self.clean()

    def test_worker_source_drift_blocks_installation(self):
        with self.assertRaisesRegex(ValueError, "unreviewed worker"):
            self.collect("source")
        self.clean()
        self.assertFalse(self.engine.started or self.engine.events[0])

    def test_one_wrong_rank_chunk_rejects_even_short_prompts_before_capture(self):
        with self.assertRaisesRegex(ValueError, "different worker host"):
            self.collect("threshold")
        self.clean()
        self.assertFalse(self.engine.started or self.engine.events[0])

    def test_partial_install_preserves_earlier_observer_and_removes_our_first_hook(self):
        with self.assertRaisesRegex(ValueError, "another probe is active"):
            self.collect("conflict")
        self.clean()
        self.assertTrue(hasattr(self.engine.members[1], "_mst_switch_rank_probe_v1"))
