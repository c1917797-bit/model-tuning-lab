"""Use real spawn and control pipes with CPU doubles to check external DP isolation."""

from collections import deque
from copy import deepcopy
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import switch_ascend_engine_cases as fx

runner = fx.runner
OUTER = "4,7,0,9,2,1"
INNER = "2,5,0,3"
GRANT = [0, 1, 4, 9]


def _environment():
    return os.environ["ASCEND_VISIBLE_DEVICES"], os.environ["ASCEND_RT_VISIBLE_DEVICES"]


def _child(pipe, job):
    # Capture the child environment at argument construction and again after
    # startup. This child never loads framework code or touches devices.
    received = []
    init = fx._Args.__init__
    build = fx._CpuEngine.from_engine_args

    def construct(args, **kw):
        received.append(_environment())
        init(args, **kw)
        if job.get("drift") == "argument":
            os.environ["ASCEND_RT_VISIBLE_DEVICES"] = INNER

    def create(*a, **k):
        engine = build(*a, **k)
        depth = job["options"]["pipeline_parallel_size"]
        if depth > 1:
            engine.batch_queue_size = depth
            engine.batch_queue = deque(maxlen=depth)
            engine.step_fn = engine.step_with_batch_queue = engine.step
            if job.get("drift") == "busy":
                engine.batch_queue.append(object())
            if job.get("drift") == "depth":
                engine.batch_queue_size += 1
        if job.get("drift") == "engine":
            os.environ["ASCEND_VISIBLE_DEVICES"] = "0,1"
        return engine

    def report(self, text):
        if text == "drift":
            os.environ["ASCEND_RT_VISIBLE_DEVICES"] = INNER
        return [*received, _environment()]

    with (
        patch.object(runner.pipeline, "CORE", job["image"]["sources"]["engine"]),
        patch.object(fx._Args, "__init__", construct),
        patch.object(fx._CpuEngine, "from_engine_args", side_effect=create),
        patch.object(fx._CpuEngine, "encode", report),
    ):
        fx._cpu_child(pipe, job)


class Partition(unittest.TestCase):
    def setUp(self):
        self.fx = fx.Process()
        self.fx.setUp()
        self.addCleanup(self.fx.doCleanups)
        env = patch.dict(
            os.environ,
            ASCEND_VISIBLE_DEVICES=OUTER,
            ASCEND_RT_VISIBLE_DEVICES=INNER,
            VLLM_DP_SIZE="1",
            VLLM_DP_RANK="0",
            VLLM_DP_RANK_LOCAL="0",
        )
        env.start()
        self.addCleanup(env.stop)
        self.job = dict(
            self.fx.job,
            visible=INNER,
            physical=OUTER,
            resources=list(GRANT),
            options=runner.engine_args(self.fx.root, dict(fx.CFG, dp=2, mtp=2), True, 4),
        )
        self.meter = fx._Meter(self.job)

    def launch(self, job):
        self.last = runner.Engine(self.meter, job, 12)
        self.addCleanup(self.last._stop)
        with (
            patch.object(runner, "sys", SimpleNamespace(platform="linux")),
            patch.object(runner, "_child", _child),
        ):
            return self.last.launch()

    def test_partition_preserves_the_full_grant_and_is_independent(self):
        source = deepcopy(self.job)
        first, second = runner.partition_jobs(self.job)
        self.assertEqual(self.job, source)
        for i, job in enumerate([first, second]):
            part = job["partition"]
            self.assertEqual(
                part,
                dict(
                    replica=i,
                    replicas=2,
                    visible=("2,5", "0,3")[i],
                    resources=GRANT[2 * i : 2 * i + 2],
                ),
            )
            self.assertEqual(
                job,
                dict(source, options=dict(source["options"], data_parallel_size=1), partition=part),
            )
        first["options"]["speculative_config"]["num_speculative_tokens"] = 3
        first["resources"][0] = 77
        first["partition"]["resources"][0] = 77
        first["stops"].clear()
        self.assertEqual(second, runner.partition_jobs(source)[1])
        self.assertEqual(self.job, source)

    def test_invalid_full_maps_and_recursive_partitions_are_rejected(self):
        for fields in (
            dict(physical="4,7,0,9,2,0"),
            dict(physical="4,7,0,09,2,1"),
            dict(visible="2,5,5,3"),
            dict(visible="2,5,0,6"),
            dict(visible="2,5,3,0"),
            dict(visible="2,5,0,-1"),
            dict(visible="2,5,0,３"),
            dict(resources=[False, 1, 4, 9]),
            dict(resources=[0, 1, 9, 4]),
            dict(resources=[0, 1], visible="2,5"),
            dict(options=dict(self.job["options"], data_parallel_size=1)),
            dict(options=dict(self.job["options"], tensor_parallel_size=2.0)),
            dict(partition=None),
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                runner.partition_jobs(dict(self.job, **fields))

    def test_partition_must_match_at_parent_and_child_admission(self):
        job = runner.partition_jobs(self.job)[0]
        for update in (
            dict(replica=1),
            dict(replica=False),
            dict(replicas=3),
            dict(visible="0,3"),
            dict(resources=[4, 9]),
            dict(resources=[False, 1]),
            dict(extra=True),
        ):
            other = dict(job, partition=dict(job["partition"], **update))
            pipe = Mock()
            with (
                self.subTest(update=update),
                patch.object(runner.multiprocessing, "get_context", side_effect=AssertionError),
                patch.object(runner.os, "setsid", create=True),
                patch.object(runner, "audit_image", side_effect=AssertionError) as audit,
                patch.dict(os.environ, {}),
            ):
                with self.assertRaises(ValueError):
                    self.launch(other)
                self.assertIsNone(self.last.proc)
                runner._child(pipe, other)
                audit.assert_not_called()
                pipe.send.assert_called_once_with((False, "ValueError"))
                self.assertEqual(_environment(), (OUTER, INNER))

    def test_cannot_inherit_another_replicas_map_or_borrow_a_grant(self):
        job = runner.partition_jobs(self.job)[1]
        pipe = Mock()
        with (
            patch.object(runner.os, "setsid", create=True),
            patch.object(runner, "audit_image", side_effect=AssertionError) as audit,
            patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="2,5"),
        ):
            runner._child(pipe, job)
            audit.assert_not_called()
            pipe.send.assert_called_once_with((False, "ValueError"))
        with patch.object(runner.multiprocessing, "get_context", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "dp_frontends_required"):
                self.launch(self.job)
            with self.assertRaises(ValueError):
                self.launch(dict(job, resources=[4, 9]))
            with self.assertRaises(ValueError):
                self.launch(dict(job, expires_unix_ns=job["expires_unix_ns"] + 1))

    def test_device_backend_cannot_be_loaded_before_narrowing(self):
        job = runner.partition_jobs(self.job)[0]
        pipe = Mock()
        with (
            patch.dict(os.environ, {}),
            patch.dict(runner.sys.modules, torch_npu=object()),
            patch.object(runner.os, "setsid", create=True),
            patch.object(runner, "audit_image", side_effect=AssertionError) as audit,
        ):
            runner._child(pipe, job)
            audit.assert_not_called()
            pipe.send.assert_called_once_with((False, "ValueError"))
            self.assertEqual(_environment(), (OUTER, INNER))

    def test_cached_receipt_cannot_substitute_another_replica(self):
        first, second = runner.partition_jobs(self.job)
        engine = self.launch(first)
        engine.ready["partition"] = second["partition"]
        with self.assertRaisesRegex(ValueError, "partition"):
            engine.verify()
        self.assertTrue(engine.close())

    def test_two_live_engines_have_disjoint_runtime_views_and_one_lease(self):
        for tp, pp in ((2, 1), (1, 2)):
            with self.subTest(tp=tp, pp=pp):
                cfg = dict(fx.CFG, tp=tp, pp=pp, dp=2)
                jobs = runner.partition_jobs(
                    dict(self.job, options=runner.engine_args(self.fx.root, cfg, True, 4))
                )
                engines = [self.launch(j) for j in jobs]
                self.assertEqual(len({h.proc.pid for h in engines}), 2)
                for h, job in zip(engines, jobs):
                    self.assertTrue(h.proc.is_alive())
                    self.assertIs(h.meter, self.meter)
                    self.assertEqual(h.verify()["partition"], job["partition"])
                    self.assertEqual(h.ready["observed"]["settings"], job["options"])
                    self.assertEqual(h.encode("report"), [(OUTER, job["partition"]["visible"])] * 2)
                    self.assertEqual(_environment(), (OUTER, INNER))
                self.meter.active = False
                for h in engines:
                    with self.assertRaisesRegex(ValueError, "ownership"):
                        h.step()
                    self.assertTrue(h.close())
                    self.assertFalse(h.proc.is_alive())
                    self.assertIn(str(h.proc.pid), self.fx.shutdowns())
                self.meter.active = True

    def test_busy_or_mismatched_pipeline_cannot_report_ready(self):
        opts = runner.engine_args(self.fx.root, dict(fx.CFG, tp=1, pp=2, dp=2), True, 4)
        job = runner.partition_jobs(dict(self.job, options=opts))[0]
        for drift in ("busy", "depth"):
            with self.subTest(drift=drift):
                with self.assertRaisesRegex(RuntimeError, "ValueError"):
                    self.launch(dict(job, drift=drift))
                self.assertIsNone(self.last.ready)
                self.assertFalse(self.last.proc.is_alive())
                self.assertIn(str(self.last.proc.pid), self.fx.shutdowns())

    def test_framework_environment_drift_rejects_ready_or_live_result(self):
        job = runner.partition_jobs(self.job)[0]
        for drift in ("argument", "engine"):
            with self.subTest(drift=drift), self.assertRaisesRegex(RuntimeError, "ValueError"):
                self.launch(dict(job, drift=drift))
            self.assertIsNone(self.last.ready)
            self.assertFalse(self.last.proc.is_alive())
            self.assertEqual(_environment(), (OUTER, INNER))
        self.assertEqual(self.fx.shutdowns(), [str(self.last.proc.pid)])
        engine = self.launch(job)
        with self.assertRaisesRegex(RuntimeError, "ValueError"):
            engine.encode("drift")
        self.assertTrue(engine.closed)
        self.assertFalse(engine.proc.is_alive())
        self.assertEqual(_environment(), (OUTER, INNER))
