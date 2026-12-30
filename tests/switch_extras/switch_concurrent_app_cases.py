"""Exercise the actual asyncio lifecycle without a listener, weights or a device."""

import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import switch_ascend_engine_cases as adapters

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_concurrent_app as app


class Serving(unittest.TestCase):
    def setUp(self):
        def use(context):
            value = context.start()
            self.addCleanup(context.stop)
            return value

        self.spec = dict(
            arm=dict(devices=2),
            resources=[0, 1],
            model="/fixture",
            model_path="/fixture",
            config=dict(adapters.CFG, prefix_cache=0),
            chunked_prefill=True,
            cleanup_s=2,
            expires_unix_ns=time.time_ns() + 60 * 10**9,
            sample_sha256=app.digest("sample"),
            source=dict(version="0.30.0"),
            patch_sha256=None,
        )
        self.steps = []
        self.failure = None
        self.http = NS(
            started=False, should_exit=False, force_exit=False, lifespan=NS(should_exit=False)
        )
        self.stack = NS(middleware_stack=None)
        self.workers = Mock()
        self.workers.start.return_value = self.workers.state.return_value = {"active": True}
        self.workers.release.return_value = {"released": True}

        @asynccontextmanager
        async def open_engine(opts):
            self.opts = opts
            self.steps.append("open")
            self.engine = NS(
                vllm_config=adapters._config(vars(opts)), log_stats=False, log_requests=False
            )

            async def tasks():
                return ("generate",)

            self.engine.get_supported_tasks = tasks
            try:
                yield self.engine
            finally:
                self.steps.append("closed")
                if self.failure == "close":
                    raise RuntimeError("engine cleanup")

        def args(**opts):
            if self.failure == "args":
                opts["trust_remote_code"] = True
            return NS(**opts, override_generation_config={}, enable_log_requests=False)

        def build(args, tasks, model):
            self.assertEqual(args.served_model_name, ["/fixture"])
            self.assertEqual((args.host, args.port), ("127.0.0.1", 17246))
            self.assertEqual(tasks, ("generate",))
            self.assertIs(model, self.engine.vllm_config.model_config)
            self.stack.state = NS()
            return self.stack

        async def init(engine, state, args, tasks):
            self.assertIs(engine, self.engine)
            state.engine_client = engine
            self.steps.append("init")

        async def serve(*, sockets):
            self.assertEqual(sockets, [sock])
            if self.failure == "startup":
                return
            self.stack.middleware_stack = Mock()
            self.http.started = True
            self.steps.append("serving")
            while not self.http.should_exit:
                await asyncio.sleep(0.002)
            self.steps.append("stopped")
            self.http.lifespan.should_exit = self.failure == "lifespan"

        self.http.serve = serve
        self.parser = Mock()
        self.parser.parse_args.return_value = NS()
        self.framework = use(
            patch.object(
                app, "_framework", return_value=(args, self.parser, open_engine, build, init)
            )
        )
        sock = self.sock = Mock()
        sock.getsockname.return_value = ("127.0.0.1", 17246)
        from contextlib import nullcontext

        use(
            patch.object(
                app, "socket", NS(AF_INET=2, SOCK_STREAM=1, socket=lambda *a: nullcontext(sock))
            )
        )
        use(patch.object(app, "sys", NS(platform="linux", modules={})))
        use(patch.object(os, "getsid", return_value=os.getpid(), create=True))
        use(patch.object(os, "getpgrp", return_value=os.getpid(), create=True))
        use(patch.dict(os.environ, {"VLLM_API_KEY": ""}))
        self.inputs = use(patch.object(app, "_check_inputs"))
        self.live = use(patch.object(app.frontend, "_live"))
        self.factory = use(patch.object(app, "Workers", return_value=self.workers))
        use(patch.object(app, "_server", return_value=self.http))
        self.handle = app.Application(
            self.spec, patch=None, hard_deadline_ns=time.perf_counter_ns() + 20 * 10**9
        )

    def test_idle_control_thread_and_orderly_shutdown(self):
        h = self.handle
        self.framework.assert_not_called()
        self.sock.bind.assert_not_called()
        self.assertEqual(h.start(), h.state())
        try:
            self.sock.bind.assert_called_once_with(("127.0.0.1", 0))
            self.parser.parse_args.assert_called_once_with([])
            self.assertTrue(h.engine_loop.is_running())
            self.assertIs(self.factory.call_args.args[0], self.engine)
            self.assertIs(self.factory.call_args.args[1], h.engine_loop)
            self.assertEqual(self.opts.model, self.opts.tokenizer)
            self.assertFalse(self.opts.trust_remote_code)
            self.assertFalse(self.opts.enable_prefix_caching)
            self.assertFalse(self.opts.async_scheduling)
            self.assertTrue(self.opts.disable_log_stats)
            self.assertEqual(h.base_url, "http://127.0.0.1:17246")
        finally:
            self.assertEqual(h.release(), {"released": True})
        self.assertTrue(h.engine_loop.is_closed())
        self.assertFalse(h._thread.is_alive())
        self.assertEqual(self.steps, ["open", "init", "serving", "stopped", "closed"])
        self.assertEqual(self.inputs.call_count, 2)
        self.workers.release.assert_called_once_with(h.hard)
        with self.assertRaises(ValueError):
            h.release()

    def test_startup_error_closes_engine_and_refuses_receipt(self):
        self.failure = "startup"
        with self.assertRaises(ValueError):
            self.handle.start()
        with self.assertRaises(ValueError):
            self.handle.release()
        self.assertEqual(self.steps, ["open", "init", "closed"])
        self.factory.assert_not_called()

    def test_constructor_drift_stops_before_engine(self):
        self.failure = "args"
        with self.assertRaises(ValueError):
            self.handle.start()
        with self.assertRaises(ValueError):
            self.handle.release()
        self.assertEqual(self.steps, [])

    def test_rank_activation_failure_aborts_and_joins(self):
        self.workers.start.side_effect = ValueError("partial activation")
        with self.assertRaises(ValueError):
            self.handle.start()
        with self.assertRaises(ValueError):
            self.handle.release()
        self.workers.abort.assert_called_once_with(self.handle.hard)
        self.assertEqual(self.steps[-2:], ["stopped", "closed"])

    def test_loss_of_rank_identity_and_abort(self):
        self.handle.start()
        self.workers.state.return_value = {"active": False}
        with self.assertRaises(ValueError):
            self.handle.state()
        self.workers.release.side_effect = RuntimeError("stale worker")
        with self.assertRaises(RuntimeError):
            self.handle.release()
        self.workers.abort.assert_called_once()
        self.assertEqual(self.steps[-1], "closed")

    def test_lifespan_failure_rejects_successful_rank_release(self):
        self.failure = "lifespan"
        self.handle.start()
        with self.assertRaises(ValueError):
            self.handle.release()
        self.workers.release.assert_called_once()
        self.assertEqual(self.steps[-1], "closed")

    def test_engine_shutdown_failure_rejects_release(self):
        self.failure = "close"
        self.handle.start()
        with self.assertRaisesRegex(RuntimeError, "engine cleanup"):
            self.handle.release()
        self.workers.release.assert_called_once()

    def test_expired_before_import(self):
        self.handle.spec["expires_unix_ns"] = time.time_ns() - 1
        with self.assertRaises(TimeoutError):
            self.handle.start()
        self.framework.assert_not_called()

    def test_cold_dp1_only(self):
        for config in (dict(prefix_cache=1), dict(tp=1, dp=2)):
            with self.assertRaises(ValueError):
                app._options(dict(self.spec, config=dict(self.spec["config"], **config)))
