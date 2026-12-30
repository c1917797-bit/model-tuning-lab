"""Run the coordinator and its real probe/IPC paths with CPU-only engine and worker doubles."""

from collections import deque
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

import switch_ascend_calibration_capture_cases as caps
import switch_ascend_engine_cases as engines
import switch_ascend_probe_cases as fx

with patch.object(sys, "path", [engines.SCRIPTS, *sys.path]):
    import switch_ascend_host as host
    import switch_rank_runtime as runtime

digest = fx.digest
PHYSICAL = "7,3,5,4,0"
VISIBLE = "3,0,4,2"
RESOURCES = [4, 7, 0, 5]


def _wait(condition):
    until = time.monotonic() + 10
    while not condition():
        if time.monotonic() >= until:
            raise TimeoutError("test process rendezvous")
        time.sleep(0.002)


class Worker(fx.Worker):
    def __init__(self, index, info):
        super().__init__(index)
        self.root, self.part, self.pp, speculative, chunked, threshold = info
        self.step = 0
        self.cfg = self.vllm_config
        self.cfg.speculative_config = NS(**speculative) if speculative else None
        self.cfg.scheduler_config.enable_chunked_prefill = chunked
        self.cfg.scheduler_config.long_prefill_token_threshold = threshold
        self.cfg.scheduler_config.max_num_seqs = 16
        self.cfg.scheduler_config.max_num_batched_tokens = 512
        self.cfg.parallel_config.pipeline_parallel_size = self.pp
        self.cfg.parallel_config.tensor_parallel_size = 2 // self.pp
        assert os.environ["ASCEND_RT_VISIBLE_DEVICES"] == self.part["visible"]

    def path(self, event, rank):
        return self.root / f"{self.width}-{self.step}-{event}-{rank}"

    def execute_model(self, scheduler_output):
        # Hold every active lane until the other replica has actually entered its worker.
        super().execute_model(scheduler_output)
        g = 2 * self.part["replica"] + self.rank
        self.path("start", g).touch()
        count = 2 if self.width == 1 else 4
        _wait(lambda: all(self.path("start", n).exists() for n in range(count)))

    def sample_tokens(self):
        if self.pp == 2 and self.rank == 0:
            return None
        return super().sample_tokens()


def _schedule(worker, inputs):
    if inputs.scheduled_new_reqs:
        text = bytes(inputs.scheduled_new_reqs[0].prompt_token_ids).decode()
        worker.width = int(text.split(" ")[1].split("-")[0])
        # A replica with no slot at width 1 makes its first call at width 5.
        worker.step = 0
    worker.step += 1
    g = 2 * worker.part["replica"] + worker.rank
    if worker.pp == 2 and worker.rank:
        _wait(lambda: worker.path("start", g - 1).exists())
    worker.execute_model(scheduler_output=inputs)
    if worker.pp == 2 and worker.rank:
        _wait(lambda: worker.path("end", g - 1).exists())
    worker.sample_tokens()
    worker.path("end", g).touch()


def _rank(pipe, index, info):
    def where(w):
        return dict(
            rank=index,
            replica=0,
            stage=index if w.pp == 2 else 0,
            lane=index if w.pp == 1 else 0,
            device=index,
            world=2,
        )

    with patch.object(fx, "Worker", Worker), patch.object(fx, "where", where):
        fx._child(pipe, index, info)


class Frontend(fx.Engine):
    worker_sources = dict(worker=fx.rank._file(Worker), runner=fx.rank._file(fx.Runner))
    chat_template = "fixture"
    eos_token_id = 2

    def __init__(self, args, part):
        self.vllm_config = engines._config(vars(args))
        self.log_stats = False
        self.engine_core = self
        self.step_fn = self.step_with_batch_queue
        self.batch_queue_size = args.pipeline_parallel_size
        self.batch_queue = deque(maxlen=self.batch_queue_size)
        self.pending, self.first, self.members = {}, True, []
        ctx = multiprocessing.get_context("spawn")
        info = (
            Path(args.model),
            part,
            args.pipeline_parallel_size,
            args.speculative_config,
            args.enable_chunked_prefill,
            args.long_prefill_token_threshold,
        )
        for i in range(2):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_rank, args=(child, i, info))
            p.start()
            child.close()
            self.members.append((p, parent))

    def step(self):
        return self.step_with_batch_queue()

    def step_with_batch_queue(self):
        if self.batch_queue:
            return self.batch_queue.pop()[0]
        schedule = fx.schedule(self.pending, self.first)
        with patch.object(fx, "_run", _schedule):
            rows = super().step()
        for row in rows:
            row.num_cached_tokens = 0
            row.outputs[0].stop_reason = 2 if row.finished else None
        if self.batch_queue_size > 1:
            self.batch_queue.appendleft((rows, schedule, None))
            return []
        return rows

    def has_unfinished_requests(self):
        return bool(self.batch_queue) or super().has_unfinished_requests()

    def get_tokenizer(self):
        return self

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode())

    def shutdown(self, timeout):
        assert super().shutdown()


def _child(pipe, job):
    def start(args, *, enable_multiprocessing):
        assert enable_multiprocessing is False
        return Frontend(args, job["partition"])

    assert job["scope"] == "ascend" and job["image"]["test"] is True
    with (
        patch.object(engines._CpuEngine, "from_engine_args", side_effect=start),
        patch.object(host.launch.pipeline, "CORE", sha256(Path(__file__).read_bytes()).hexdigest()),
    ):
        engines._cpu_child(pipe, dict(job, fixture=True))


class Joined(unittest.TestCase):
    def run_group(self, pp, *, incumbent=False):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        cfg = dict(
            fx.CFG,
            tp=2 // pp,
            pp=pp,
            dp=2,
            batch=16,
            max_num_seqs=16,
            max_num_batched_tokens=512,
            kv_cache_gib=1,
            graph=0,
        )
        meter = engines._Meter(
            dict(scope="ascend", resources=RESOURCES, expires_unix_ns=time.time_ns() + 90 * 10**9)
        )
        pin = sha256(Path(engines.__file__).read_bytes()).hexdigest()
        image = dict(
            test=True,
            versions=dict(python=sys.version.split()[0], vllm_ascend="0.30.0"),
            sources=dict(engine=pin, args=pin),
        )
        test = caps.Capture()
        plugin = None if incumbent else digest("removable test plugin")
        test.setup_arm("old_best" if incumbent else "new_optimized", mtp=1, pin=plugin)
        name = test.c["name"]
        arm = dict(test.c["arm"], devices=4)
        test.c.update(config=cfg, arm=arm, timeout_s=30, coordinated_dp=True)
        if incumbent:
            test.c["old_best_evidence_sha256"] = digest("independent test source")
        profiles = dict(configs={name: cfg})
        profiles["old" if incumbent else "new"] = dict(chunked_prefill=True, coordinated_dp=True)
        plan = dict(arms={name: arm}, preflight=dict(profiles=profiles))
        activations = []

        def start(actual, settings, chunk):
            self.assertEqual(actual, name)
            self.base = host._launch(
                meter,
                root=root,
                options=host.launch.engine_args(root, settings, chunk, 4),
                image=image,
                physical=PHYSICAL,
                visible=VISIBLE,
                stops=[2],
                timeout=30,
                coordinated_dp=True,
            )
            return self.base

        controller = NS(
            plan=plan,
            start=start,
            replica_evidence={},
            audit=activations.append,
            count=4,
            pins=dict(worker=fx.rank._file(Worker), runner=fx.rank._file(fx.Runner)),
            timeout=30,
            patch=fx.Plugin,
        )
        test.factory = runtime.make_factory(
            lambda n, s: host.FixedSession(controller, n, s), patch_sha256=plugin
        )
        with (
            patch.object(sys, "path", [engines.SCRIPTS, str(Path(__file__).parent), *sys.path]),
            patch.object(host.launch, "sys", NS(platform="linux")),
            patch.object(host.launch, "_child", _child),
            patch.object(time, "perf_counter_ns", fx._process_clock),
            patch.object(host.probe, "clock_domain", return_value=fx.CLOCK),
            patch.dict(
                os.environ,
                ASCEND_VISIBLE_DEVICES=PHYSICAL,
                ASCEND_RT_VISIBLE_DEVICES=VISIBLE,
                VLLM_DP_SIZE="1",
                VLLM_DP_RANK="0",
                VLLM_DP_RANK_LOCAL="0",
            ),
        ):
            raw = test.collect()
            self.assertEqual(os.environ["ASCEND_RT_VISIBLE_DEVICES"], VISIBLE)
        self.assertTrue(self.base.closed)
        self.assertEqual(self.base.release_status, [True, True])
        self.assertTrue(all(not e.proc.is_alive() for e in self.base.engines))
        self.assertEqual(len(raw["end"]["ranks"]), 4)
        self.assertTrue(all(r["released"] for r in raw["end"]["ranks"]))
        self.assertEqual([r["replica"] for r in raw["start"]["ranks"]], [0, 0, 1, 1])
        self.assertEqual(activations[1]["replica_binding"], raw["replicas"])
        for template in raw["replicas"]["probes"]:
            self.assertEqual([m["where"]["replica"] for m in template["metadata"]], [0, 0])
        groups = caps.calibration.verify(test.c, json.loads(json.dumps(raw)), test.sample)
        for width, group in zip((1, 5, 8, 16), groups):
            ranks = group["execution"]["ranks"]
            for i, rank in enumerate(ranks):
                slots = [x[0] for x in rank["steps"][0]["slots"]] if rank["steps"] else []
                self.assertEqual(slots, list(range(i // 2, width, 2)))
        self.assertFalse(groups[0]["execution"]["ranks"][2]["steps"])
        return test, raw

    def test_tp_workers_and_control_replay(self):
        test, raw = self.run_group(1)
        plan = dict(preflight=dict(profiles=dict(new=dict(coordinated_dp=True))))
        doc = dict(
            activations=[[dict(start=raw["start"])]],
            replicas={test.sample: raw["replicas"]},
            grant=dict(resources=RESOURCES),
        )
        host.replica_probe.verify_control(plan, doc)
        for field in (
            "partition",
            "pid",
            "replacement",
            "rank",
            "activation",
            "grant",
            "missing",
            "extra",
        ):
            with self.subTest(field=field), self.assertRaises((ValueError, KeyError)):
                changed = deepcopy(doc)
                proof = changed["replicas"][test.sample]
                a, b = proof["probes"]
                if field == "partition":
                    b["partition"]["visible"] = a["partition"]["visible"]
                elif field == "pid":
                    b["pid"] = a["pid"]
                elif field == "replacement":
                    b["pid"] += 1_000_000
                elif field == "rank":
                    b["metadata"][0]["where"]["replica"] = 1
                elif field == "activation":
                    b["metadata"][0]["state"]["activation_sha256"] = digest("different")
                elif field == "grant":
                    changed["grant"]["resources"].reverse()
                elif field == "missing":
                    proof["probes"].pop()
                else:
                    changed["replicas"][digest("extra")] = proof
                host.replica_probe.verify_control(plan, changed)
        group = deepcopy(raw["groups"][1])
        group["execution"]["ranks"][0]["steps"][0]["slots"][0][0] = 1
        with self.assertRaisesRegex(ValueError, "external replica assignment"):
            caps.calibration.execution.verify_routes(group, 2)

    def test_pp_idle_rank_and_non_sampling_stage(self):
        self.run_group(2)
