"""An owned AsyncLLM and loopback server inside one leased, spawned child only."""

import asyncio
from concurrent.futures import Future
from contextlib import asynccontextmanager
from copy import deepcopy
import inspect
import os
from pathlib import Path
import socket
import sys
import threading
import time

import switch_ascend_engine as launch
import switch_concurrent_frontend as frontend
import switch_concurrent_source as sources
from switch_concurrent_workers import Workers
from switch_trial import digest, require


_NS = 10**9
_LOCAL = "127.0.0.1"
_CORE = Path("/vllm-workspace/vllm/vllm")


def _budget(spec, until):
    left = min(until - time.perf_counter_ns(), spec["expires_unix_ns"] - time.time_ns())
    if left <= 0:
        raise TimeoutError("service window closed")
    return left / _NS


def _check_inputs(spec):
    from switch_ascend_host import _snapshot

    model = Path(spec["model_path"])
    version = sources.checked(spec["source"])["version"]
    require(
        sys.platform == "linux"
        and model.is_absolute()
        and str(model.resolve(strict=True)) == spec["model"] == spec["model_path"]
        and spec["physical"] == os.getenv("ASCEND_VISIBLE_DEVICES")
        and spec["visible"] == os.getenv("ASCEND_RT_VISIBLE_DEVICES")
        and len(launch.mapped_devices(spec["physical"], spec["visible"], spec["resources"]))
        == spec["arm"]["devices"]
        and spec["image"]["versions"]["python"] == sys.version.split()[0]
        and spec["image"] == launch.audit_image("/", version)
        and spec["source"] == sources.inventory("/")
        and spec["snapshot_sha256"] == _snapshot(model),
        "service image, visibility or checkpoint changed",
    )


def _options(spec):
    opts = launch.engine_args(
        spec["model_path"], spec["config"], spec["chunked_prefill"], len(spec["resources"])
    )
    launch._require_launch(dict(options=opts, resources=spec["resources"]))
    require(not opts["enable_prefix_caching"], "service requires a cold cache")
    return opts


def _framework(version):
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    if version == "0.30.0":
        from vllm.entrypoints.launchers.api_server.app_state import init_app_state
        from vllm.entrypoints.launchers.api_server.entry import (
            build_async_engine_client_from_engine_args as engine,
        )
        from vllm.entrypoints.launchers.app import build_app
        from vllm.entrypoints.launchers.cli_args import make_arg_parser
    else:
        require(version == "0.23.0", "unsupported serving version")
        from vllm.entrypoints.openai.api_server import (
            build_app,
            build_async_engine_client_from_engine_args as engine,
            init_app_state,
        )
        from vllm.entrypoints.openai.cli_args import make_arg_parser

    for obj in (
        AsyncEngineArgs,
        FlexibleArgumentParser,
        engine,
        build_app,
        init_app_state,
        make_arg_parser,
    ):
        path = Path(inspect.getfile(inspect.unwrap(obj))).resolve(strict=True)
        require(
            path.relative_to(_CORE).as_posix() in sources.SOURCES[version],
            "foreign serving entry point",
        )
    return (
        AsyncEngineArgs,
        make_arg_parser(FlexibleArgumentParser()),
        engine,
        build_app,
        init_app_state,
    )


@asynccontextmanager
async def _open(spec, expected, port, deadline):
    args_cls, parser, open_engine, build_app, init_app_state = _framework(spec["source"]["version"])
    # Do not let the parent command line supply server options, routes or models.
    args = parser.parse_args([])
    vars(args).update(deepcopy(expected))
    vars(args).update(
        host=_LOCAL,
        port=port,
        served_model_name=[spec["model"]],
        disable_fastapi_docs=True,
        enable_log_requests=False,
        disable_uvicorn_access_log=True,
    )
    opts = args_cls(**deepcopy(expected))
    require(
        digest({k: getattr(opts, k) for k in expected}) == digest(expected)
        and opts.override_generation_config == {}
        and opts.enable_log_requests is False,
        "changed constructor arguments",
    )
    _budget(spec, deadline)
    async with open_engine(opts) as engine:
        launch.observed(engine, expected)
        tasks = await engine.get_supported_tasks()
        require("generate" in tasks and engine.log_requests is False, "wrong task or logging")
        app = build_app(args, tasks, engine.vllm_config.model_config)
        await init_app_state(engine, app.state, args, tasks)
        _budget(spec, deadline)
        yield app, engine


def _server(app, port, cleanup_s):
    import uvicorn

    async def scoped(scope, receive, send):
        # The ASGI lifespan initializes the stack. Serve only within an
        # installed, per-session observation, never during rank transitions.
        if scope["type"] == "lifespan":
            return await app(scope, receive, send)
        stack = app.middleware_stack
        if not isinstance(stack, frontend.Observer) or (
            scope.get("method"),
            scope.get("path"),
        ) not in {("GET", "/v1/models"), ("POST", "/v1/completions")}:
            await send({"type": "http.response.start", "status": 404, "headers": []})
            return await send({"type": "http.response.body", "body": b""})
        return await app(scope, receive, send)

    return uvicorn.Server(
        uvicorn.Config(
            scoped,
            host=_LOCAL,
            port=port,
            workers=1,
            loop="asyncio",
            http="h11",
            ws="none",
            proxy_headers=False,
            access_log=False,
            log_config=None,
            lifespan="on",
            timeout_graceful_shutdown=cleanup_s,
        )
    )


class Application:
    """The control thread owns Workers. Only the serving thread runs asyncio."""

    def __init__(self, spec, *, patch, hard_deadline_ns):
        self.spec, self.patch = deepcopy(spec), patch
        self.model, self.model_path = spec["model"], spec["model_path"]
        self.hard = hard_deadline_ns
        self.deadline = self.hard - spec["cleanup_s"] * _NS
        self._ready, self._done = Future(), Future()
        self._closing = threading.Event()
        self._workers = self._thread = self._started = None

    async def _run(self):
        self.engine_loop = asyncio.get_running_loop()
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((_LOCAL, 0))
            port = sock.getsockname()[1]
            self.base_url = f"http://{_LOCAL}:{port}"
            async with _open(self.spec, self._expected, port, self.deadline) as pair:
                self.app, self.engine_client = pair
                server = self._http = _server(self.app, port, self.spec["cleanup_s"])
                task = asyncio.create_task(server.serve(sockets=[sock]))
                try:
                    while not server.started and not task.done():
                        _budget(self.spec, self.deadline)
                        await asyncio.sleep(0.01)
                    require(
                        server.started
                        and not task.done()
                        and not server.should_exit
                        and callable(self.app.middleware_stack)
                        and not self._closing.is_set(),
                        "serving startup failed",
                    )
                    self._ready.set_result(True)
                    while not self._closing.is_set():
                        require(
                            not task.done() and not server.should_exit, "unexpected server exit"
                        )
                        await asyncio.sleep(0.02)
                finally:
                    server.should_exit = True
                    await task
                require(
                    not server.force_exit and not server.lifespan.should_exit,
                    "incomplete server shutdown",
                )

    def _thread_main(self):
        try:
            asyncio.run(self._run())
        except BaseException as exc:
            self._done.set_exception(exc)
            if not self._ready.done():
                self._ready.set_exception(exc)
        else:
            self._done.set_result(True)

    def _live(self, until):
        _budget(self.spec, until)
        require(
            self._thread.is_alive()
            and self.engine_loop.is_running()
            and self._http.started
            and not self._http.should_exit
            and not self._closing.is_set(),
            "lost service",
        )
        frontend._live(self, self.spec["source"], self.spec)

    def start(self):
        spec = self.spec
        require(
            self._thread is None
            and not self._closing.is_set()
            and sys.platform == "linux"
            and os.getsid(0) == os.getpid() == os.getpgrp()
            and not any(sys.modules.get(m) for m in ("vllm", "torch_npu"))
            and not os.getenv("VLLM_API_KEY"),
            "need a fresh isolated serving child",
        )
        _budget(spec, self.deadline)
        _check_inputs(spec)
        self._expected = _options(spec)
        os.environ.update(
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            VLLM_NO_USAGE_STATS="1",
            VLLM_ENABLE_V1_MULTIPROCESSING="1",
            VLLM_WORKER_MULTIPROC_METHOD="spawn",
            VLLM_USE_V2_MODEL_RUNNER="0",
        )
        self._thread = threading.Thread(target=self._thread_main, daemon=True)
        self._thread.start()
        self._ready.result(timeout=_budget(spec, self.deadline))
        self._live(self.deadline)
        self._workers = Workers(
            self.engine_client,
            self.engine_loop,
            **{
                k: spec[k]
                for k in (
                    "sample_sha256",
                    "arm",
                    "config",
                    "chunked_prefill",
                    "source",
                    "patch_sha256",
                )
            },
            patch=self.patch,
        )
        result = self._workers.start(self.deadline)
        self._live(self.deadline)
        self._started = digest(result)
        return result

    def state(self):
        require(self._started is not None, "serving process not active")
        self._live(self.deadline)
        state = self._workers.state(self.deadline)
        require(digest(state) == self._started, "serving ranks changed")
        return state

    def release(self):
        require(not self._closing.is_set(), "serving process already closed")
        try:
            require(self._started is not None, "no verified serving startup")
            self._live(self.hard)
            result = self._workers.release(self.hard)
            self._live(self.hard)
        except BaseException:
            if self._workers is not None:
                self._workers.abort(self.hard)
            raise
        finally:
            self._started = None
            self._closing.set()
            if self._thread is not None and self._thread.ident is not None:
                self._thread.join(_budget(self.spec, self.hard))
                require(not self._thread.is_alive(), "serving shutdown timed out")
                self._done.result(timeout=0)
        _check_inputs(self.spec)
        _budget(self.spec, self.hard)
        return result
