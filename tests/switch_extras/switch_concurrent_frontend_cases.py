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
            ("0.30.0", "f8e5b8a672a76fc25da9e033cbe7a483db88d5e35baf3bc49f556c384534a479"),
            ("0.23.0", "b1a906c842def597591e710e95c737c52df4d1c2c8bc1adaaac70fe3836da6c8"),
        ):
            table = sources.SOURCES[version]
            self.assertEqual(images[version]["sources"]["engine"], table[sources.ENGINE])
            self.assertEqual(
                images[version]["sources"]["client"], table["v1/engine/core_client.py"]
            )
            self.assertEqual(images[version]["sources"]["scheduler"], table["config/scheduler.py"])
            record = dict(schema="switch-completion-source/v1", version=version, sources=table)
            self.assertEqual(digest(sources.checked(record)), fingerprint)
            for name in table:
                bad = deepcopy(record)
                bad["sources"][name] = digest("different")
                with self.assertRaises(ValueError):
                    sources.checked(bad)


class Core:
    async def add_request_async(self, request):
        pass


class Engine:
    def __init__(self, options):
        self.vllm_config = adapters._config(options)
        self.vllm_config.scheduler_config.stream_interval = 1
        self.log_stats = False
        self.calls = 0
        self.model_runner = NS()
        self.engine_core = Core()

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
            if cls is Core:
                return self.core / "v1/engine/core_client.py"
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

    def bind(self, stop_ids=None):
        return front.observe(
            self.h,
            self.source,
            self.start,
            max_tokens=8,
            patch_sha256=None,
            deadline_ns=self.until,
            stop_ids=stop_ids,
        )

    async def asgi(self, scope, receive, send):
        await receive()
        await scope["app"].state.engine_client.engine_core.add_request_async(
            NS(
                request_id=scope["fixture_id"],
                prompt_token_ids=[10, 11],
                sampling_params=NS(
                    max_tokens=8,
                    stop=[],
                    stop_token_ids=[3, 2],
                    all_stop_token_ids={2, 3},
                    eos_token_id=3,
                    ignore_eos=False,
                ),
            )
        )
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

    def exchange(self, tap, reverse=True):
        tap.begin()
        batch = {"a": "first", "b": "second"}
        rows = []
        index = len(tap.record["segments"])
        for key, text in reversed(batch.items()) if reverse else batch.items():
            rid = f"request-{index}-{key}"
            events = wire.events()
            for event in events:
                event["id"] = rid
            raw = wire.frames(events)

            async def receive():
                return dict(
                    type="http.request",
                    body=front.client.request_body(self.h.model, text, 8, stop_ids=tap.stop_ids),
                )

            async def send(event):
                pass

            app = self.h.app
            scope = dict(
                type="http",
                method="POST",
                path="/v1/completions",
                app=app,
                fixture=raw,
                fixture_id=rid,
            )
            asyncio.run_coroutine_threadsafe(
                app.middleware_stack(scope, receive, send), self.h.engine_loop
            ).result(2)
            result = front.client._stream(enumerate(raw, 1), wire.MODEL, 8, stop_ids=tap.stop_ids)
            rows.insert(
                0 if reverse else len(rows),
                dict(result, prompt_sha256=sha256(text.encode()).hexdigest()),
            )
        tap.seal(batch, rows, self.until)
        return rows

    def check(self, record, rows):
        return front.verify(record, self.source, self.start, [rows], set(), patch_sha256=None)

    def test_exact_generation_stops_and_independent_response_replay(self):
        stops = [2, 3]
        with self.bind(stops) as tap:
            warm = self.exchange(tap)
            timed = self.exchange(tap, reverse=False)

        def verify(record, rows, ids=stops):
            return front.verify(
                record,
                self.source,
                self.start,
                [warm, rows],
                set(),
                patch_sha256=None,
                stop_ids=ids,
            )

        self.assertEqual(verify(tap.record, timed), {k: [0, 1] for k in front.ORDER})
        self.assertNotIn("private", json.dumps(tap.record))
        # A different valid EOS must still match the exact emitted response.
        for field, value in (
            ("answer_sha256", digest([1, 2])),
            ("tokens", 3),
            ("stop_id", 3),
            ("stop_id", False),
            ("finish", "length"),
        ):
            changed = deepcopy(timed)
            changed[0][field] = value
            with self.assertRaises(ValueError):
                verify(tap.record, changed)
        for key in ("core_stop_sha256", "output_sha256"):
            copy = deepcopy(tap.record)
            copy["segments"][0]["observed"][0][key] = digest("drift")
            with self.assertRaises(ValueError):
                verify(copy, timed)
        for ids in (None, [3], [3, 2]):
            with self.assertRaises(ValueError):
                verify(tap.record, timed, ids)

    def test_same_client_and_worker_async_snapshot_reversed_responses(self):
        with self.bind() as tap:
            rows = self.exchange(tap)
            self.assertIsNot(self.h.app.middleware_stack, self.original)
        self.assertIs(self.h.app.middleware_stack, self.original)
        self.assertEqual(self.h.engine_client.calls, 2)
        self.assertEqual(self.check(tap.record, rows), {k: [1, 0] for k in front.ORDER})
        self.assertNotIn("add_request_async", vars(self.h.engine_client.engine_core))
        self.assertNotIn("request-0", json.dumps(tap.record))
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

    def test_replay_rejects_repeated_order_and_engine_input_drift(self):
        with self.bind() as tap:
            rows = self.exchange(tap)
        for key, value in [
            *((k, v) for k in front.ORDER for v in (False, 1, -1, 2)),
            ("core_input_sha256", digest([10])),
            ("core_request_sha256", digest("request-0-a")),
        ]:
            record = deepcopy(tap.record)
            record["segments"][0]["observed"][0][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.check(record, rows)

    def test_warmups_separate_and_reordering_is_not_proof_of_scheduling(self):
        with self.bind() as tap:
            warm = self.exchange(tap, reverse=False)
            rows = self.exchange(tap)

        def replay():
            return front.verify(
                tap.record, self.source, self.start, [warm, rows], set(), patch_sha256=None
            )

        base = replay()
        self.assertEqual(base, {k: [1, 0] for k in front.ORDER})
        for i, event in enumerate(tap.record["segments"][1]["observed"]):
            event["submit"] = 1 - i
        comparison = front.compare_orders(base, replay())
        self.assertFalse(comparison["scheduler_order_observed"])
        self.assertFalse(comparison["causal_attribution_permitted"])
        phases = comparison["phases"]
        self.assertEqual(phases["submit"]["changed_positions"], 2)
        self.assertEqual(
            phases["submit"]["first_difference"], dict(position=0, control_row=1, candidate_row=0)
        )
        self.assertIsNone(phases["ingress"]["first_difference"])
        tap.record["segments"][0]["observed"][0]["submit"] = 1
        with self.assertRaises(ValueError):
            replay()

    def test_changed_core_client_is_refused_before_any_rpc(self):
        (self.core / "v1/engine/core_client.py").write_bytes(b"changed")
        with self.assertRaises(ValueError), self.bind():
            self.fail()
        self.assertEqual(self.h.engine_client.calls, 0)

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
