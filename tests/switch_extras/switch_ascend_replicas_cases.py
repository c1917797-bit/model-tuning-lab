"""Exercise the DP coordinator with independent, CPU-only spawn/Pipe engines."""

from copy import deepcopy
import json
import os
import sys
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import switch_ascend_engine_cases as fx

with patch.object(sys, "path", [fx.SCRIPTS, *sys.path]):
    import switch_ascend_replicas as dp


def _child(pipe, job):
    index = job["partition"]["replica"]
    step = fx._CpuEngine.step
    calls = 0

    def execute(engine):
        nonlocal calls
        calls += 1
        (engine.path / ("steps-%d" % index)).write_text(str(calls))
        if job.get("barrier") and calls == 1:
            stop = time.monotonic() + 8
            while not (engine.path / ("steps-%d" % (1 - index))).exists():
                if time.monotonic() >= stop:
                    raise RuntimeError("sequential replica step")
                time.sleep(0.01)
        if index == 1 and job.get("delay"):
            time.sleep(job["delay"])
        if index == 1 and calls == 1 and job.get("partial"):
            return []
        items = step(engine)
        if index == 1 and job.get("fault") == "cache":
            items[0].num_cached_tokens = 1
        if index == 1 and job.get("fault") == "cross":
            items[0].request_id = "r0"
        return list(reversed(items))

    with (
        patch.object(fx._CpuEngine, "step", execute),
        patch.object(
            fx._CpuEngine,
            "chat_template",
            "changed" if index == 1 and job.get("drift") else "local",
        ),
    ):
        fx._cpu_child(pipe, job)


class Frontends(unittest.TestCase):
    def setUp(self):
        self.fx = fx.Process()
        self.fx.setUp()
        self.addCleanup(self.fx.doCleanups)
        env = patch.dict(
            os.environ,
            ASCEND_VISIBLE_DEVICES="4,2,7,9",
            ASCEND_RT_VISIBLE_DEVICES="1,3,0,2",
            VLLM_DP_SIZE="1",
            VLLM_DP_RANK="0",
            VLLM_DP_RANK_LOCAL="0",
        )
        env.start()
        self.addCleanup(env.stop)

    def start(self, **kw):
        cfg = dict(fx.CFG, dp=2, prefix_cache=0)
        job = dict(
            self.fx.job,
            resources=[2, 9, 4, 7],
            physical="4,2,7,9",
            visible="1,3,0,2",
            options=fx.runner.engine_args(self.fx.root, cfg, True, 4),
            **kw,
        )
        self.meter = fx._Meter(job)
        self.front = dp.Replicas(self.meter, job, 15)
        self.addCleanup(self.front.close)
        with (
            patch.object(fx.runner, "sys", NS(platform="linux")),
            patch.object(fx.runner, "_child", _child),
        ):
            return self.front.launch()

    def submit(self, names):
        for i, rid in enumerate(names):
            token = self.front.add_request(
                rid, {"prompt_token_ids": [2, i]}, self.front.sampling_factory(n=1)
            )
            self.assertEqual(self.front.internal[token], rid)
            self.assertEqual(self.front.routes[rid], i % 2)

    def assert_stopped(self):
        self.assertTrue(self.front.closed)
        self.assertEqual(len(self.front.release_status), 2)
        for engine in self.front.engines:
            self.assertTrue(engine.closed)
            self.assertFalse(engine.proc and engine.proc.is_alive())

    def test_overlap_order_idle_and_group_boundary(self):
        front = self.start(barrier=True)
        self.assertEqual(len({e.proc.pid for e in front.engines}), 2)
        self.assertEqual(json.loads(json.dumps(front.verify())), front.ready)
        self.assertTrue(front.reset_prefix_cache())
        self.assertEqual(front.decode(front.encode("ids")), "ids")
        self.assertEqual(front.apply_chat_template(["ids"]), "ids")
        ids = ["r%d" % i for i in range(5)]
        self.submit(ids)
        self.assertTrue(front.has_unfinished_requests())
        self.assertEqual([x.request_id for x in front.step()], ids)
        self.assertFalse(front.has_unfinished_requests())
        self.assertEqual(list(front.routes), ids)
        front.finish_group()
        self.assertEqual((front.routes, front.internal), ({}, {}))
        self.submit(["solo"])
        self.assertEqual([x.request_id for x in front.step()], ["solo"])
        front.finish_group()
        self.assertEqual(
            [(self.fx.root / ("steps-%d" % i)).read_text() for i in (0, 1)], ["2", "1"]
        )
        self.assertTrue(front.close())
        self.assertFalse(front.close())
        self.assert_stopped()
        self.assertCountEqual(self.fx.shutdowns(), [str(e.proc.pid) for e in front.engines])

    def test_cancel_only_the_routed_requests_and_do_not_reuse_the_group(self):
        front = self.start()
        self.submit(["r0", "r1", "r2"])
        front.abort_request(["r1", "r2"])
        self.assertEqual([e.has_unfinished_requests() for e in front.engines], [True, False])
        front.abort_request("r0")
        self.assertFalse(front.has_unfinished_requests())
        with self.assertRaises(ValueError):
            front.finish_group()
        self.assert_stopped()

    def test_idle_replica_is_not_stepped_after_early_completion(self):
        front = self.start(partial=True)
        ids = ["r%d" % i for i in range(16)]
        self.submit(ids)
        self.assertEqual([x.request_id for x in front.step()], ids[::2])
        self.assertTrue(front.has_unfinished_requests())
        self.assertEqual([x.request_id for x in front.step()], ids[1::2])
        front.finish_group()
        self.assertEqual(
            [(self.fx.root / ("steps-%d" % i)).read_text() for i in (0, 1)], ["1", "2"]
        )
        self.assertTrue(front.close())

    def test_admission_failure_after_registration_cancels_both(self):
        front = self.start()
        self.submit(["r0"])
        second = front.engines[1]
        original = second.add_request

        def duplicate(*args):
            original(*args)
            return next(iter(front.internal))

        with patch.object(second, "add_request", duplicate), self.assertRaises(ValueError):
            front.add_request("r1", {"prompt_token_ids": [5]}, front.sampling_factory(n=1))
        self.assert_stopped()
        self.assertEqual(front.release_status, [True, True])

    def test_loss_of_lease_cannot_return_success_even_if_the_parent_closes(self):
        front = self.start()
        self.submit(["r0", "r1"])
        self.meter.active = False
        with self.assertRaises(ValueError):
            front.step()
        self.assert_stopped()
        self.assertEqual(front.release_status, [False, False])

    def test_completed_ids_cannot_be_replayed_across_groups(self):
        front = self.start()
        self.submit(["r0"])
        front.step()
        front.finish_group()
        with self.assertRaises(ValueError):
            self.submit(["r0"])
        self.assert_stopped()

    def test_wrong_output_owner_or_cache_releases_both_peers(self):
        for fault in ("cache", "cross"):
            with self.subTest(fault=fault):
                front = self.start(fault=fault)
                self.submit(["r0", "r1"])
                with self.assertRaises(ValueError):
                    front.step()
                self.assert_stopped()

    def test_launch_drift_closes_every_peer(self):
        with self.assertRaises(ValueError):
            self.start(drift=True)
        self.assert_stopped()
        self.assertEqual(len(self.fx.shutdowns()), 2)

    def test_partial_launch_is_not_a_release_receipt(self):
        original = fx.runner.Engine.launch

        def fail(engine):
            if engine.job["partition"]["replica"] == 1:
                raise RuntimeError("startup failure")
            return original(engine)

        with (
            patch.object(fx.runner.Engine, "launch", fail),
            self.assertRaisesRegex(RuntimeError, "startup failure"),
        ):
            self.start()
        self.assert_stopped()
        self.assertEqual(self.front.release_status, [True, False])

    def test_timeout_on_one_replica_attempts_all_exits(self):
        front = self.start(delay=2)
        self.submit(["r0", "r1"])
        front.engines[1].timeout = 0.1
        with self.assertRaises(TimeoutError):
            front.step()
        self.assert_stopped()
        self.assertFalse(front.release_status[1])

    def test_late_group_reply_is_not_delivered(self):
        front = self.start(delay=0.2)
        self.submit(["r0", "r1"])
        front.timeout = 0.1
        with self.assertRaises(TimeoutError):
            front.step()
        self.assert_stopped()

    def test_changed_live_partition_fails_even_when_options_match(self):
        front = self.start()
        front.engines[1].ready["partition"] = deepcopy(front.engines[0].ready["partition"])
        with self.assertRaises(ValueError):
            front.verify()
        self.assert_stopped()

    def test_close_continues_after_unproven_shutdown(self):
        front = self.start()
        original = front.engines[0].close

        def fail():
            original()
            raise OSError("no proof")

        with patch.object(front.engines[0], "close", fail):
            self.assertFalse(front.close())
        self.assertEqual(front.release_status, [False, True])
        self.assertEqual(front.close_errors, [(0, "close", "OSError")])
        self.assert_stopped()
