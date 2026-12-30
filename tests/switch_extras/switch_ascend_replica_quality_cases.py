"""Run the real quality collector over CPU process fixtures. No datasets or device APIs."""

from copy import deepcopy
from hashlib import sha256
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
    import switch_ascend_replica_quality as quality
    import switch_ascend_public_quality as public
    import switch_cycle_quality as collector


def _consume(worker, inputs):
    # This quality path has no fixed-batch barrier or timing hooks.
    super(joined.Worker, worker).execute_model(inputs)
    return worker.sample_tokens() is not None


class _Frontend(joined.Frontend):
    def __init__(self, args, part):
        super().__init__(args, part)
        self.index = part["replica"]
        self.root = Path(args.model)
        self.sent = set()

    def decode(self, tokens, **kw):
        return "A" if tokens == [1] else bytes(tokens).decode()

    def step_with_batch_queue(self):
        if self.batch_queue:
            return self.batch_queue.pop()[0]
        schedule = fx.schedule(self.pending, True)
        sampled = self.collective_rpc(_consume, args=(schedule,), timeout=8)
        assert sampled == [self.batch_queue_size == 1, True]
        token = 2 if self.index and (self.root / "diverge").exists() else 1
        screen = (self.root / "screen").exists()
        rows = []
        for rid, ids in list(self.pending.items()):
            done = not screen or rid in self.sent
            if done:
                del self.pending[rid]
            self.sent.add(rid)
            rows.append(
                NS(
                    request_id=rid,
                    prompt_token_ids=ids,
                    num_cached_tokens=0,
                    finished=done,
                    outputs=[
                        NS(
                            index=0,
                            token_ids=[token, 2] if screen and done else [token],
                            text="A",
                            finish_reason=("stop" if screen else "length") if done else None,
                            stop_reason=2 if screen and done else None,
                        )
                    ],
                )
            )
        if self.batch_queue_size > 1:
            self.batch_queue.appendleft((rows, schedule, None))
            return []
        return rows


def _child(pipe, job):
    def start(args, *, enable_multiprocessing):
        assert enable_multiprocessing is False
        return _Frontend(args, job["partition"])

    assert job["image"]["test"] is True
    with (
        patch.object(engines._CpuEngine, "from_engine_args", side_effect=start),
        patch.object(host.launch.pipeline, "CORE", sha256(Path(__file__).read_bytes()).hexdigest()),
    ):
        engines._cpu_child(pipe, dict(job, fixture=True))


class Quality(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for context in (
            patch.object(sys, "path", [engines.SCRIPTS, str(Path(__file__).parent), *sys.path]),
            patch.object(host.launch, "sys", NS(platform="linux")),
            patch.object(host.launch, "_child", _child),
            patch.object(host.probe, "clock_domain", return_value=fx.CLOCK),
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
        self.data = {}

    def audit(self, record):
        pin = digest(record)
        self.assertNotIn(pin, self.data)
        self.data[pin] = deepcopy(record)
        return pin

    def setup_engine(self, pp=1, name="old_best"):
        self.name = name
        cfg = self.cfg = dict(
            fx.CFG,
            tp=2 // pp,
            pp=pp,
            dp=2,
            mtp=0 if name == "new_optimized" else fx.CFG["mtp"],
            batch=32,
            max_num_seqs=16,
            max_num_batched_tokens=512,
            kv_cache_gib=1,
            graph=0,
        )
        meter = self.meter = engines._Meter(
            dict(
                scope="ascend",
                resources=joined.RESOURCES,
                expires_unix_ns=time.time_ns() + 60 * 10**9,
            )
        )
        hardware = digest("hardware")
        meter.grant["hardware_sha256"] = hardware
        meter.active = dict(purpose="quality", grant_sha256=digest(meter.grant))
        meter.clock_sha256 = fx.CLOCK
        pin = sha256(Path(engines.__file__).read_bytes()).hexdigest()
        self.image = dict(
            test=True,
            versions=dict(python=sys.version.split()[0], vllm_ascend="0.30.0"),
            sources=dict(engine=pin, args=pin),
        )
        self.arm = dict(devices=4, hardware_sha256=hardware)
        self.binding = dict(
            arm_sha256=digest(self.arm),
            settings_sha256=quality.settings_pin(cfg, True),
            devices=4,
            clock_sha256=fx.CLOCK,
            generation=public._generation(False),
            environment_sha256=digest(self.image),
            template_sha256=digest("fixture"),
            mtp=cfg["mtp"],
        )
        self.pins = dict(worker=fx.rank._file(joined.Worker), runner=fx.rank._file(fx.Runner))
        self.plan = dict(
            arms={name: self.arm},
            preflight=dict(
                settings_sha256={name: self.binding["settings_sha256"]},
                profiles=dict(
                    old=dict(chunked_prefill=True, coordinated_dp=True),
                    new=dict(chunked_prefill=True, coordinated_dp=True),
                    configs={name: cfg},
                ),
            ),
        )
        self.engine = None

    def start(self, name, settings, chunk):
        self.assertEqual(name, self.name)
        engine = self.engine = host._launch(
            self.meter,
            root=self.root,
            options=host.launch.engine_args(self.root, settings, chunk, 4),
            image=self.image,
            physical=joined.PHYSICAL,
            visible=joined.VISIBLE,
            stops=[2],
            timeout=20,
            coordinated_dp=True,
        )
        self.addCleanup(engine.close)
        self.assertIsInstance(engine, quality.QualityReplicas)
        return engine

    def activate(self, patch_pin=None):
        controller = NS(
            plan=self.plan,
            billing=self.meter,
            image=self.image,
            start=self.start,
            audit=self.audit,
            count=4,
            patch=None,
            patch_pin=patch_pin,
            pins=self.pins,
            timeout=20,
        )
        factory = collector.bind(
            lambda *a: host.Runtime._quality(controller, *a), audit=self.audit, timeout_s=30
        )
        return factory(self.name, self.arm, self.binding)

    def test_candidate_config_only_and_decline_unverified_patch(self):
        self.setup_engine(name="new_optimized")
        with self.activate() as (active, generate):
            generate("mmlu", 1, ("a", "b"), self.binding["generation"])
        self.check_clean()
        self.assertTrue(active["released"])
        self.assertEqual(self.data[active["release_sha256"]]["counts"], [1, 1])
        with (
            self.assertRaisesRegex(ValueError, "unreviewed replica quality"),
            self.activate(digest("patch")),
        ):
            self.fail("unexpected patch support")
        self.check_clean()

    def check_clean(self):
        self.assertTrue(self.engine.closed)
        self.assertTrue(all(not e.proc.is_alive() for e in self.engine.engines))
        self.assertEqual(self.engine.release_status, [True, True])

    def test_tp_and_pp_fresh_canaries_public_width_and_short_tail(self):
        for pp in (1, 2):
            with self.subTest(pp=pp):
                self.setup_engine(pp)
                with self.activate() as (active, generate):
                    self.assertFalse(active["released"])
                    self.assertEqual(len(set(active["rank_proofs"])), 4)
                    generation = self.binding["generation"]
                    # No label or model answer is used for these private CPU requests.
                    result = generate(
                        "mmlu", 1, tuple(f"fixture {i}" for i in range(33)), generation
                    )
                    self.assertEqual(len(result["rows"]), 33)
                    generate("mmlu", 2, ("short",), generation)
                self.check_clean()
                self.assertTrue(active["released"])
                service = self.data[active["service_sha256"]]
                self.assertEqual([w["physical"] for w in service["workers"]], joined.RESOURCES)
                self.assertEqual(len({w["local"]["pid"] for w in service["workers"]}), 4)
                release = self.data[active["release_sha256"]]
                self.assertEqual(release["counts"], [17, 17])
                groups = [self.data[pin] for pin in release["groups"]]
                self.assertEqual([len(g["routes"]) for g in groups], [32, 1, 1])
                self.assertEqual([r["replica"] for g in groups for r in g["routes"]], [0, 1] * 17)
                for g in groups:
                    self.assertEqual(g["lease_sha256"], digest(self.meter.active))
                self.assertEqual(len({e["pid"] for e in release["exits"]}), 2)
                canary = self.data[active["canary_sha256"]]
                self.assertEqual(len(self.data[canary["group_sha256"]]["routes"]), 2)
                self.assertNotIn(canary["group_sha256"], release["groups"])

    def test_divergent_canary_cannot_start_quality(self):
        self.setup_engine()
        (self.root / "diverge").touch()
        with self.assertRaisesRegex(ValueError, "divergent replica canary"), self.activate():
            self.fail("unexpected activation")
        self.check_clean()

    def test_foreign_lease_cannot_be_settled(self):
        self.setup_engine()
        with self.assertRaisesRegex(ValueError, "different replica quality lease"):
            with self.activate() as (active, generate):
                generate("mmlu", 1, ("a", "b"), self.binding["generation"])
                self.meter.active["nonce"] = "new lease"
        self.assertFalse(active["released"])
        self.check_clean()

    def test_no_measured_work_on_second_replica(self):
        self.setup_engine()
        with self.assertRaisesRegex(ValueError, "incomplete quality replica coverage"):
            with self.activate() as (active, generate):
                generate("mmlu", 1, ("a",), self.binding["generation"])
        self.assertFalse(active["released"])
        self.check_clean()

    def test_cross_replica_worker_alias(self):
        self.setup_engine()
        inspect = quality.probe.inspect_workers
        pids = []

        def drift(*a, **kw):
            rows = inspect(*a, **kw)
            pids.append(rows[0]["pid"])
            rows[0]["pid"] = pids[0]
            return rows

        with (
            patch.object(quality.probe, "inspect_workers", side_effect=drift),
            self.assertRaisesRegex(ValueError, "aliased or changed quality worker"),
            self.activate(),
        ):
            self.fail("unexpected activation")
        self.check_clean()

    def test_benchmark_lease_cannot_use_quality_width(self):
        meter = NS(active=dict(purpose="benchmark"))
        with self.assertRaisesRegex(ValueError, "independent quality lease"):
            quality.QualityReplicas(meter, dict(stops=[2]), 10).launch()
