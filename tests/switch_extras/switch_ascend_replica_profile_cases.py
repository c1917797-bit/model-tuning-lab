"""Spawn real CPU frontends and rank processes with synthetic schedules and CSVs."""

from copy import deepcopy
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import switch_ascend_replica_probe_cases as joined

fx, engines, host, digest = joined.fx, joined.engines, joined.host, joined.digest
with patch.object(sys, "path", [engines.SCRIPTS, *sys.path]):
    import switch_ascend_profile_worker as backend
    import switch_ascend_replica_profile as multi
    import switch_cycle_profile as bridge
    import switch_reprofile as rp
    import switch_reprofile_incident as incident

PROMPTS = [[1, 2, 3, 4, 5], [6, 7], [8, 9, 10]]
IDENTITY = digest("profile-fixture")


class Runner:
    def __init__(self, root, global_rank):
        self.root, self.rank = root, global_rank
        self.tick, self.events = 0, []

    def execute_model(self, schedule):
        self.tick += 1
        self.events.append(fx._process_clock())
        # A sequential call cannot pass this rendezvous.
        self.root.joinpath(f"{self.tick}-{self.rank}").touch()
        joined._wait(lambda: all(self.root.joinpath(f"{self.tick}-{i}").exists() for i in range(4)))

    def sample_tokens(self):
        return [1]


class Worker(fx.Worker):
    def __init__(self, rank, info):
        super().__init__(rank)
        root, options, offset = info
        self.vllm_config = engines._config(options)
        self.model_runner = Runner(root, offset + rank)


class Capture:
    def __init__(self, folder, index, runner):
        self.folder, self.index, self.runner = Path(folder), index, runner

    def __enter__(self):
        self.runner.events.clear()
        return self

    def step(self):
        pass

    def __exit__(self, *exc):
        rows = ["Device_id,Rank ID,Kernel Name,Kernel Type,Start Time(ns),Duration(ns),synthetic"]
        rows.extend(
            f"{self.index},{self.index},MatMul,AI_CORE,{t},1,true" for t in self.runner.events
        )
        self.folder.joinpath("kernel_details.csv").write_text("\n".join(rows))


def _rank(pipe, index, info):
    observed = fx.where

    def where(w):
        return dict(observed(w), world=info[1]["tensor_parallel_size"])

    def create(*args):
        nonlocal obj
        obj = Worker(*args)
        return obj

    obj = None
    profiler = NS(
        ProfilerActivity=NS(CPU=1, NPU=2),
        tensorboard_trace_handler=lambda f, **kw: f,
        profile=lambda **kw: Capture(kw["on_trace_ready"], index, obj.model_runner),
    )
    with (
        patch.object(fx, "Worker", create),
        patch.object(fx, "where", where),
        patch.object(backend, "_clock", return_value=fx.CLOCK),
        patch.object(
            backend,
            "time",
            NS(
                time_ns=fx._process_clock,
                perf_counter_ns=fx._process_clock,
                monotonic_ns=time.monotonic_ns,
            ),
        ),
        patch.object(backend, "_backend", return_value=(NS(synchronize=lambda: None), profiler)),
    ):
        fx._child(pipe, index, info)


def _run(worker, inputs):
    worker.model_runner.execute_model(inputs)
    worker.model_runner.sample_tokens()


class Frontend(joined.Frontend):
    def __init__(self, args, job):
        self.vllm_config = engines._config(vars(args))
        self.log_stats = False
        self.engine_core = self
        self.pending, self.members, self.batch_queue = {}, [], []
        ctx = multiprocessing.get_context("spawn")
        tp = args.tensor_parallel_size
        offset = job.get("partition", {}).get("replica", 0) * tp
        info = (Path(args.model) / f"group-{tp}", job["options"], offset)
        info[0].mkdir(exist_ok=True)
        for i in range(tp):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_rank, args=(child, i, info))
            p.start()
            child.close()
            self.members.append((p, parent))

    def add_request(self, rid, prompt, params):
        self.index, self.limit = 0, params.max_tokens
        return super().add_request(rid, prompt, params)

    def step(self):
        schedule = fx.schedule(self.pending, self.index == 0)
        schedule.scheduled_cached_reqs = NS(
            req_ids=[rid + "-1234ad29" for rid in self.pending] if self.index else []
        )
        if self.index:
            schedule.scheduled_spec_decode_tokens = {}
            schedule.total_num_scheduled_tokens = len(self.pending)
            schedule.num_scheduled_tokens = dict.fromkeys(schedule.num_scheduled_tokens, 1)
        self.collective_rpc(_run, args=(schedule,), timeout=15)
        self.index += 1
        done = self.index == self.limit
        rows = [
            NS(
                request_id=rid,
                prompt_token_ids=ids,
                num_cached_tokens=0,
                finished=done,
                outputs=[
                    NS(
                        index=0,
                        token_ids=[1] * self.index,
                        text="",
                        stop_reason=None,
                        finish_reason="length" if done else None,
                    )
                ],
            )
            for rid, ids in self.pending.items()
        ]
        if done:
            self.pending.clear()
        return rows


def _child(pipe, job):
    def start(args, *, enable_multiprocessing):
        assert enable_multiprocessing is False
        return Frontend(args, job)

    assert job["image"]["test"] is True
    with patch.object(engines._CpuEngine, "from_engine_args", side_effect=start):
        engines._cpu_child(pipe, dict(job, fixture=True))


class Profiles(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for context in (
            patch.object(sys, "path", [engines.SCRIPTS, str(Path(__file__).parent), *sys.path]),
            patch.object(host.launch, "sys", NS(platform="linux")),
            patch.object(host.launch, "_child", _child),
            patch.object(host.probe, "clock_domain", return_value=fx.CLOCK),
            patch.object(backend, "_clock", return_value=fx.CLOCK),
            patch.dict(
                os.environ,
                ASCEND_VISIBLE_DEVICES=joined.PHYSICAL,
                ASCEND_RT_VISIBLE_DEVICES=joined.VISIBLE,
                VLLM_DP_SIZE="1",
                VLLM_DP_RANK="0",
                VLLM_DP_RANK_LOCAL="0",
            ),
        ):
            context.start()
            self.addCleanup(context.stop)
        self.cfg = dict(
            fx.CFG,
            tp=2,
            dp=2,
            mtp=0,
            max_num_seqs=16,
            max_num_batched_tokens=512,
            kv_cache_gib=1,
            graph=0,
        )
        self.meter = engines._Meter(
            dict(
                scope="ascend",
                resources=joined.RESOURCES,
                expires_unix_ns=time.time_ns() + 90 * 10**9,
            )
        )

    def collect(self, dp, *, fault=False):
        cfg = dict(self.cfg, tp=4 // dp, dp=dp)
        run = "baseline" if dp == 1 else "reprofile"
        self.meter.active = dict(purpose=run, grant_sha256=digest(self.meter.grant))
        pin = sha256(Path(engines.__file__).read_bytes()).hexdigest()
        image = dict(
            test=True,
            versions=dict(python=sys.version.split()[0], vllm_ascend="0.30.0"),
            sources=dict(engine=pin, args=pin),
        )

        def launch(name, settings, chunk):
            self.assertEqual((name, settings, chunk), ("new_native", cfg, True))
            base = host._launch(
                self.meter,
                root=self.root,
                options=host.launch.engine_args(self.root, cfg, True, 4),
                image=image,
                physical=joined.PHYSICAL,
                visible=joined.VISIBLE,
                stops=[2],
                timeout=20,
                coordinated_dp=dp > 1,
            )
            self.engine = base
            self.addCleanup(base.close)
            return base

        self.meter.profile = lambda owner, sid: owner
        runtime = NS(
            start=launch,
            billing=self.meter,
            profiles=PROMPTS,
            target_replicas=True,
            profile_inputs_sha256=digest(PROMPTS),
            native=IDENTITY,
            timeout=30,
            pins=dict(worker=fx.rank._file(Worker), runner=fx.rank._file(Runner)),
        )
        journal = []
        hooks = bridge.bind(
            lambda name, settings: host.Runtime.open_profile(runtime, name, settings),
            run_id=run,
            identity_sha256=IDENTITY,
            expected_ranks=4,
            journal=journal.append,
        )
        with hooks["profile_activation"](cfg) as proof:
            if fault:
                # The two replicas retain the same aggregate count. A swapped
                # warmup distribution must fail before starting the profiler.
                for rank, worker in enumerate(hooks["profile_step"].workers):
                    read = worker.read_window
                    worker.read_window = lambda index, read=read, rank=rank: dict(
                        read(index), tokens=2 if rank < 2 else 8
                    )
            params = dict(
                run_id=run,
                identity_sha256=IDENTITY,
                treatment_sha256=digest(cfg),
                step=hooks["profile_step"],
                capture=hooks["profile_capture"],
            )
            if dp > 1 and not fault:
                paired = rp.reprofile(self.root / "baseline", self.root / run, **params)
                self.assertEqual(paired["status"], "compared", paired)
                result = json.loads((self.root / run / "receipt.json").read_bytes())
                self.assertEqual(paired["after_sha256"], result["receipt_sha256"])
            else:
                result = rp.collect(self.root / run, expected_ranks=4, **params)
        self.assertTrue(proof["released"])
        self.assertEqual(len(journal[0]["releases"]), 5)
        self.assertTrue(self.engine.closed)
        if dp > 1:
            self.assertEqual(self.engine.release_status, [True, True])
            self.assertTrue(all(not e.proc.is_alive() for e in self.engine.engines))
        incident._collector(
            dict(
                collector=result,
                collector_sha256=result["receipt_sha256"],
                stage="release",
                run_id=run,
                runtime_sha256=IDENTITY,
                treatment_sha256=digest(cfg),
                devices=4,
            )
        )
        if fault:
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["stage"], "warmup")
            self.assertEqual(journal[0]["exports"], [])
            return
        self.assertEqual(result["status"], "collected", result)
        self.assertEqual(result, rp._read(self.root / run))
        self.assertEqual(result["layout"], journal[0]["layout"])
        return result

    def test_paired_uneven_real_process_captures_and_tamper(self):
        before, after = self.collect(1), self.collect(2)
        self.assertEqual([r["tokens"] for r in before["windows"][2]], [10] * 4)
        self.assertEqual([r["tokens"] for r in after["windows"][2]], [8, 8, 2, 2])
        self.assertEqual([r["tokens"] for r in after["windows"][3]], [2, 2, 1, 1])
        self.assertEqual([r["physical"] for r in after["layout"]["ranks"]], joined.RESOURCES)
        self.assertEqual([r["local_rank"] for r in after["layout"]["ranks"]], [0, 1, 0, 1])
        pair = rp.pair(self.root / "baseline", self.root / "reprofile")
        self.assertEqual(pair["status"], "compared", pair)
        self.assertTrue(pair["synthetic"])
        # Re-sign the corrupted export in the double. Rejection must come from
        # the worker identity and time checks, even before receipt comparison.
        raw = self.root / "reprofile" / "raw"
        path = raw / "rank-2" / "kernel_details.csv"
        content = path.read_bytes()
        start = after["windows"][2][2]["start_ns"]
        first_end = after["windows"][2][2]["end_ns"]
        overlaps_next = after["windows"][3][2]["end_ns"] - start
        self.assertGreater(overlaps_next, first_end - start)
        for data, error in (
            (content.replace(b"0,0,MatMul", b"0,2,MatMul"), "wrong worker rank"),
            (content + f"\n0,0,MatMul,AI_CORE,{start},{overlaps_next},true".encode(), "crosses"),
        ):
            path.write_bytes(data)
            proofs = deepcopy(after["exports"])
            proofs[2]["csv_sha256"] = sha256(data).hexdigest()
            with self.assertRaisesRegex(ValueError, error):
                rp._analyze(
                    raw, after["plan"], after["windows"], layout=after["layout"], exports=proofs
                )
        path.write_bytes(content)
        for change in (
            lambda x: x["windows"][2][2].update(tokens=8),
            lambda x: x["layout"]["ranks"][2].update(physical=4),
            lambda x: x["exports"][3].update(steps_sha256=digest("stale")),
            lambda x: x["windows"][0][3].update(start_ns=x["windows"][0][0]["end_ns"]),
            lambda x: x["layout"].update(grant_sha256=digest("another grant")),
            lambda x: x["layout"].update(lease_sha256=before["layout"]["lease_sha256"]),
            lambda x: x["layout"]["prompts"].reverse(),
            lambda x: x.pop("layout"),
        ):
            record = deepcopy(after)
            change(record)
            record.pop("receipt_sha256")
            record["receipt_sha256"] = digest(record)
            (self.root / "reprofile" / "receipt.json").write_text(json.dumps(record))
            self.assertEqual(
                rp.pair(self.root / "baseline", self.root / "reprofile")["status"], "failed"
            )

    def test_reject_idle_cached_delayed_speculative_and_local_overflow(self):
        multi.validate(self.cfg, PROMPTS)
        for change in (
            dict(dp=4),
            dict(pp=2),
            dict(prefix_cache=1),
            dict(mtp=1),
            dict(max_num_seqs=1),
            dict(max_num_batched_tokens=6),
        ):
            with self.assertRaises(ValueError):
                multi.validate(dict(self.cfg, **change), PROMPTS)

    def test_bad_warmup_partition_releases_all_frontends(self):
        self.collect(2, fault=True)
