"""Cross the observation boundary in memory. No listener or installed framework required."""

import asyncio
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT / "scripts"), str(Path(__file__).parent), *sys.path]):
    import switch_concurrent_source as sources
    import switch_concurrent_frontend as front
    import switch_concurrent_client_cases as wire
    import switch_ascend_engine_cases as adapters
    import switch_ascend_probe_worker as worker
    import switch_ascend_engine as adapter
    from switch_trial import digest


class Source(unittest.TestCase):
    def test_inventory_pins_and_fixed_image_agree(self):
        images = json.loads(adapter.REGISTRY.read_bytes())
        for version, fingerprint in (
            ("0.30.0", "e667e86cb8f22ce08a3a685fdb6984dc911f7e493e8917bf14a4bc7c2a44cd61"),
            ("0.23.0", "8c0ea02c235ad8bf489d914e1769ddd59b15e0c38774f2a349f8354025574788"),
        ):
            table = sources.SOURCES[version]
            self.assertEqual(images[version]["sources"]["engine"], table[sources.ENGINE])
            self.assertEqual(images[version]["sources"]["scheduler"], table["config/scheduler.py"])
            record = dict(schema="switch-completion-source/v1", version=version, sources=table)
            self.assertEqual(digest(sources.checked(record)), fingerprint)
            for name in table:
                bad = deepcopy(record)
                bad["sources"][name] = digest("different")
                with self.assertRaises(ValueError):
                    sources.checked(bad)


class Engine:
    def __init__(self, options):
        self.vllm_config = adapters._config(options)
        self.vllm_config.scheduler_config.stream_interval = 1
        self.log_stats = False
        self.calls = 0
        self.model_runner = NS()

    async def collective_rpc(self, fn, *, args, timeout):
        assert fn is worker.inspect_rank and timeout > 0
        self.calls += 1
        return [fn(self, *args)]


class Completion:
    def __init__(self, engine):
        self.engine_client = engine


class Serving(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.core = self.root / "vllm-workspace/vllm/vllm"
        version = "0.30.0"
        table = {}
        for name in sources.SOURCES[version]:
            p = self.core / name
            p.parent.mkdir(parents=True, exist_ok=True)
            data = f"raise AssertionError({name!r})".encode()
            p.write_bytes(data)
            table[name] = sha256(data).hexdigest()
        self._use(patch.dict(sources.SOURCES, {version: table}))
        self.source = sources.inventory(self.root)

        def file(cls):
            return self.core / (
                "v1/engine/async_llm.py"
                if cls is Engine
                else "entrypoints/openai/completion/serving.py"
            )

        self._use(patch.object(front.inspect, "getfile", file))
        pins = json.loads(adapter.REGISTRY.read_bytes())[version]["sources"]
        self._use(
            patch.object(worker, "_file", lambda cls: pins["worker" if cls is Engine else "runner"])
        )
        self._use(patch.object(worker, "clock_domain", lambda: digest("test-clock")))
        coords = dict(rank=0, replica=0, stage=0, lane=0)
        self._use(patch.object(worker, "identity", lambda _: dict(coords, device=0, world=1)))
        cfg = dict(adapters.CFG, tp=1, pp=1, dp=1, prefix_cache=0)
        engine = Engine(adapter.engine_args("test-model", cfg, True, 1))
        self.original = self.asgi
        app = NS(
            middleware_stack=self.original,
            state=NS(engine_client=engine, openai_serving_completion=Completion(engine)),
        )
        loop = asyncio.new_event_loop()
        ready = threading.Event()
        loop.call_soon(ready.set)
        thread = threading.Thread(target=loop.run_forever)
        thread.start()
        self.addCleanup(loop.close)
        self.addCleanup(thread.join, 3)
        self.addCleanup(loop.call_soon_threadsafe, loop.stop)
        self.assertTrue(ready.wait(2))
        self.h = NS(
            app=app,
            engine_client=engine,
            engine_loop=loop,
            model_path="test-model",
            model=wire.MODEL,
        )
        sample = digest("fixture-sample")
        state = worker.inspect_rank(engine, sample, None, "inspect")
        self.start = dict(
            sample_sha256=sample,
            activation_sha256=digest("test-start"),
            ranks=[
                dict(
                    coords,
                    before_sha256=state["state_sha256"],
                    activation_sha256=state["activation_sha256"],
                )
            ],
            config=cfg,
            arm=dict(devices=1),
            chunked_prefill=True,
        )
        self.until = time.perf_counter_ns() + 10**10

    def _use(self, mock):
        mock.start()
        self.addCleanup(mock.stop)

    def bind(self):
        return front.observe(
            self.h, self.source, self.start, max_tokens=8, patch_sha256=None, deadline_ns=self.until
        )

    async def asgi(self, scope, receive, send):
        await receive()
        await send(
            dict(
                type="http.response.start",
                status=200,
                headers=[(b"content-type", b"text/event-stream")],
            )
        )
        for data in scope["fixture"]:
            await send(dict(type="http.response.body", body=data, more_body=True))
        await send(dict(type="http.response.body", body=b"", more_body=False))

    def exchange(self, tap):
        tap.begin()
        batch = {"a": "first", "b": "second"}
        rows = []
        for key, text in reversed(batch.items()):
            events = wire.events()
            for event in events:
                event["id"] = key
            raw = wire.frames(events)

            async def receive():
                return dict(
                    type="http.request", body=front.client.request_body(self.h.model, text, 8)
                )

            async def send(event):
                pass

            app = self.h.app
            scope = dict(type="http", method="POST", path="/v1/completions", app=app, fixture=raw)
            asyncio.run_coroutine_threadsafe(
                app.middleware_stack(scope, receive, send), self.h.engine_loop
            ).result(2)
            result = front.client._stream(enumerate(raw, 1), wire.MODEL, 8)
            rows.insert(0, dict(result, prompt_sha256=sha256(text.encode()).hexdigest()))
        tap.seal(batch, rows, self.until)
        return rows

    def check(self, record, rows):
        front.verify(record, self.source, self.start, [rows], set(), patch_sha256=None)

    def test_same_client_and_worker_async_snapshot_reversed_responses(self):
        with self.bind() as tap:
            rows = self.exchange(tap)
            self.assertIsNot(self.h.app.middleware_stack, self.original)
        self.assertIs(self.h.app.middleware_stack, self.original)
        self.assertEqual(self.h.engine_client.calls, 2)
        self.check(tap.record, rows)
        self.assertNotIn(wire.MODEL, json.dumps(tap.record))
        for mode in ("missing", "changed", "pair", "release", "sample", "reused", "engine"):
            record = deepcopy(tap.record)
            seg = record["segments"][0]
            if mode == "missing":
                seg["observed"].pop()
            elif mode == "changed":
                seg["observed"][0]["stream_sha256"] = digest("different")
            elif mode == "pair":
                seg["requests"].reverse()
            elif mode == "release":
                record["restored"] = False
            elif mode == "sample":
                record["sample_sha256"] = digest("stale")
            elif mode == "reused":
                record["after"] = record["before"]
            else:
                record["after"]["ranks"][0]["pid"] += 1
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.check(record, rows)

    def test_source_drift_before_sending(self):
        (self.core / "entrypoints/openai/completion/protocol.py").write_bytes(b"changed")
        with self.assertRaises(ValueError), self.bind():
            self.fail()
        self.assertEqual(self.h.engine_client.calls, 0)
        self.assertIs(self.h.app.middleware_stack, self.original)

    def test_buffering_or_wrong_engine_prevents_observation(self):
        scheduler = self.h.engine_client.vllm_config.scheduler_config
        for bad in (2, True):
            scheduler.stream_interval = bad
            with self.assertRaises(ValueError), self.bind():
                self.fail()
        scheduler.stream_interval = 1
        self.h.app.state.engine_client = object()
        with self.assertRaises(ValueError), self.bind():
            self.fail()
        self.assertEqual(self.h.engine_client.calls, 0)

    def test_drift_at_end_restores_stack(self):
        with self.assertRaises(ValueError), self.bind() as tap:
            self.exchange(tap)
            self.h.engine_client.vllm_config.scheduler_config.stream_interval = 4
        self.assertIs(self.h.app.middleware_stack, self.original)

    def test_lost_ownership_cannot_overwrite_external_change(self):
        def other():
            pass

        with self.assertRaises(ValueError), self.bind():
            self.h.app.middleware_stack = other
        self.assertIs(self.h.app.middleware_stack, other)
