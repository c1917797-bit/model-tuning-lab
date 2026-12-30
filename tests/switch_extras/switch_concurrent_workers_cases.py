"""Use real rank inspection on a private asyncio loop. No service or device imports."""

import asyncio
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_concurrent_ranks_cases as fixture
    import switch_concurrent_workers as lifecycle
    from switch_trial import digest


class Treatment:
    def __init__(self, worker):
        self.worker = worker
        self.pin = None

    def active_sha256(self):
        return self.pin

    def enable(self, pin):
        self.pin = pin
        if getattr(self.worker, "fail", False):
            raise ValueError("partial activation")

    def disable(self):
        self.pin = None


def deadline():
    return time.perf_counter_ns() + 3_000_000_000


class Lifecycle(unittest.TestCase):
    def setUp(self):
        f = self.f = fixture.AsyncRanks()
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.calls = []
        self.busy = 0
        client = self.client = f.handle.engine_client
        client.output_processor = NS(
            has_unfinished_requests=lambda: bool(self.busy),
            get_num_unfinished_requests=lambda: self.busy,
        )
        client.engine_core = object()
        client.is_running, client.errored = True, False
        client.collective_rpc = self.rpc
        self.peaks = [124, 357]
        for w in f.workers:
            w.device = NS(type="npu", index=w.rank)
            w.model_runner = Model(w.device)
        for target in [*f.workers, client]:
            cfg = target.vllm_config
            cfg.parallel_config.distributed_executor_backend = "mp"
            model = cfg.model_config
            model.model = model.tokenizer = "/test"
            model.trust_remote_code, model.dtype = False, "bfloat16"
        change = patch.object(fixture.worker, "_memory", lambda w: self.peaks[w.rank])
        change.start()
        self.addCleanup(change.stop)
        self.kw = dict(
            sample_sha256=f.start["sample_sha256"],
            config=f.start["config"],
            chunked_prefill=True,
            arm=dict(
                devices=2,
                **{k + "_sha256": digest(k) for k in ("model", "hardware", "runtime", "tokenizer")},
            ),
        )

    async def rpc(self, fn, *, args, timeout):
        self.assertIs(fn, lifecycle._snapshot)
        self.assertIs(asyncio.get_running_loop(), self.f.handle.engine_loop)
        self.assertTrue(0 < timeout <= 3)
        self.calls.append(args[0])
        rows = [fn(NS(worker=w), *args) for w in reversed(self.f.workers)]
        if getattr(self, "omit", None) == args[0]:
            return rows[:-1]
        return rows

    def owner(self, active=False, **kwargs):
        core = self.f.handle
        fields = dict(self.kw, source=self.f.source)
        if active:
            fields.update(patch=Treatment, patch_sha256=digest("patch"))
        fields.update(kwargs)
        return lifecycle.Workers(core.engine_client, core.engine_loop, **fields)

    def clean(self):
        for w in self.f.workers:
            self.assertNotIn(lifecycle._OWNER, vars(w))
            self.assertNotIn(fixture.worker._QUALITY, vars(w))

    def test_scoped_two_versions_and_real_release_shape(self):
        for version in fixture.SOURCES:
            self.f.prepare(version)
            for enabled in (False, True):
                self.calls.clear()
                owner = self.owner(active=enabled)
                self.assertEqual(self.calls, [])
                self.clean()
                start = owner.start(deadline())
                seen = set()
                pin = lifecycle.engine.settings(self.kw["config"], True)
                lifecycle.engine._launch(start, self.kw["arm"], self.kw["sample_sha256"], pin, seen)
                self.assertEqual(owner.state(deadline()), start)
                for w in self.f.workers:
                    self.assertEqual(fixture.worker._QUALITY in vars(w), enabled)
                close = owner.release(deadline())
                self.assertEqual(lifecycle.engine._exit(start, close, seen), self.peaks)
                self.assertEqual(self.calls, ["attach", "activate", "state", "release"])
                self.clean()
                owner.abort(deadline())
                for method in (owner.start, owner.state, owner.release):
                    with self.assertRaises(ValueError):
                        method(deadline())

    def test_partial_activation_or_missing_reply_cleans_all_owned_ranks(self):
        self.f.workers[0].fail = True
        with self.assertRaisesRegex(ValueError, "partial activation"):
            self.owner(True).start(deadline())
        self.clean()
        self.f.workers[0].fail = False
        for action in ("attach", "activate", "state", "release"):
            self.omit = action
            owner = self.owner(True)
            with self.assertRaisesRegex(ValueError, "incomplete service ranks"):
                owner.start(deadline())
                getattr(owner, action)(deadline())
            self.clean()

    def test_identity_state_and_peak_drift(self):
        w = self.f.workers[0]
        for target, key, value in (
            (w.model_runner, "model", Model(w.device)),
            (w.vllm_config.model_config, "max_model_len", 257),
            (w.vllm_config.model_config, "dtype", "float32"),
            (w.vllm_config.scheduler_config, "long_prefill_token_threshold", 63),
            (w.vllm_config.cache_config, "kv_cache_memory_bytes", 1 << 28),
        ):
            owner = self.owner(True)
            owner.start(deadline())
            with patch.object(target, key, value), self.assertRaises(ValueError):
                owner.state(deadline())
            self.clean()
        owner = self.owner(True)
        owner.start(deadline())
        self.peaks[0] = 0
        with self.assertRaisesRegex(ValueError, "memory peak"):
            owner.release(deadline())
        self.clean()

    def test_foreign_instance_and_existing_patch_remain_owned(self):
        first = self.owner(True)
        live = first.start(deadline())
        with self.assertRaisesRegex(ValueError, "foreign service"):
            self.owner(True).start(deadline())
        self.assertEqual(first.state(deadline()), live)
        first.release(deadline())
        self.clean()
        w = self.f.workers[0]
        foreign = (("other", "session"), Treatment(w))
        setattr(w, fixture.worker._QUALITY, foreign)
        with self.assertRaisesRegex(ValueError, "foreign service"):
            self.owner().start(deadline())
        self.assertIs(vars(w)[fixture.worker._QUALITY], foreign)

    def test_frontend_and_deadline_reject_without_activation(self):
        with self.assertRaises(ValueError):
            self.owner(patch=Treatment)
        with self.assertRaises(ValueError):
            self.owner(config=dict(self.kw["config"], dp=2))
        with self.assertRaises(TimeoutError):
            self.owner(True).start(time.perf_counter_ns() - 1)
        self.busy = 1
        with self.assertRaisesRegex(ValueError, "busy"):
            self.owner(True).start(deadline())
        self.assertFalse(self.calls)
        self.clean()

    def test_busy_or_timed_out_guard_needs_later_cleanup(self):
        owner = self.owner(True)
        owner.start(deadline())
        self.busy = 1
        with self.assertRaisesRegex(ValueError, "busy"):
            owner.state(deadline())
        self.busy = 0
        owner.abort(deadline())
        self.clean()
        cancelled = threading.Event()

        async def stalled(fn, *, args, timeout):
            if args[0] == "state":
                try:
                    await asyncio.sleep(10)
                finally:
                    cancelled.set()
            return await self.rpc(fn, args=args, timeout=timeout)

        self.client.collective_rpc = stalled
        owner = self.owner(True)
        owner.start(deadline())
        with self.assertRaises(TimeoutError):
            owner.state(time.perf_counter_ns() + 100_000_000)
        self.assertTrue(cancelled.wait(3))
        owner.abort(deadline())
        self.clean()

    def test_changed_device_or_resident_model_rejected(self):
        w = self.f.workers[1]
        for obj, key, new in ((w.model_runner, "device", NS(type="cpu", index=1)), (w, "rank", 0)):
            with patch.object(obj, key, new), self.assertRaises(ValueError):
                self.owner(True).start(deadline())
            self.clean()

    def test_patch_replacing_model_on_disable_cannot_claim_restoration(self):
        class BadPatch(Treatment):
            def disable(self):
                super().disable()
                self.worker.model_runner.model = Model(self.worker.device)

        owner = self.owner(True, patch=BadPatch)
        owner.start(deadline())
        with self.assertRaisesRegex(ValueError, "loaded model"):
            owner.release(deadline())
        self.clean()

    def test_clock_worker_code_and_controller_changes_block_proofs(self):
        for target, key, value in (
            (fixture.worker, "clock_domain", lambda: digest("other clock")),
            (fixture.worker, "code_pin", lambda: digest("other code")),
            (fixture.worker, "_file", lambda cls: digest("other runner")),
            (self.client, "engine_core", object()),
            (self.client, "is_running", False),
            (self.client, "errored", True),
        ):
            owner = self.owner(True)
            owner.start(deadline())
            with patch.object(target, key, value), self.assertRaises(ValueError):
                owner.state(deadline())
            owner.abort(deadline())
            self.clean()

    def test_real_inspection_before_and_after_without_reusing_launch(self):
        async def rpc(fn, *, args, timeout):
            if fn is fixture.worker.inspect_rank:
                return [fn(w, *args) for w in self.f.workers]
            return await self.rpc(fn, args=args, timeout=timeout)

        self.client.collective_rpc = rpc
        owner = self.owner(True)
        start = owner.start(deadline())
        rows = [
            fixture.ranks.read(self.f.handle, start, self.f.source, digest("patch"), deadline())
            for _ in range(2)
        ]
        fixture.ranks.verify(*rows, start, self.f.source, digest("patch"), set())
        owner.release(deadline())
        self.clean()


class Model:
    def __init__(self, device):
        self.device = device
        self.model = self

    def parameters(self):
        return iter([NS(device=self.device)])
