"""Pure ASGI messages. No HTTP listener, application framework or model."""

import asyncio
from contextvars import Context
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_concurrent_observer as observed
    from switch_trial import digest


PIN = "a" * 64
PROMPT = b'{"prompt":  "sensitive bytes"}'


def expected(tag):
    return dict(
        request_body_sha256=sha256(PROMPT).hexdigest(),
        stream_sha256=sha256(b"data: " + tag + b"\n\ndata: [DONE]\n\n").hexdigest(),
    )


async def echo(scope, receive, send):
    if scope["method"] == "GET":
        return "list"
    await receive()
    await receive()
    for event in scope["events"]:
        await send(event)
    if "wait" in scope:
        scope["ready"].set()
        await scope["wait"].wait()
    if "after" in scope:
        scope["after"]()
    return "served"


class Core:
    async def add_request_async(self, request):
        if hasattr(request, "submitted"):
            request.submitted.set()
            await request.allow_ack.wait()
        if getattr(request, "error", False):
            raise RuntimeError
        return getattr(request, "result", None)


async def completion(scope, receive, send):
    await receive()
    await receive()
    core = scope["app"].state.engine_client.engine_core
    req = scope["request"]
    if "entered" in scope:
        scope["entered"].set()
        await scope["admit"].wait()
    for _ in range(scope.get("calls", 1)):
        future = core.add_request_async(req)
        if scope.get("lost"):
            await Context().run(asyncio.create_task, future)
        else:
            await asyncio.create_task(future)
    if "acked" in scope:
        scope["acked"].set()
        await scope["finish"].wait()
    for event in scope["events"]:
        await send(event)
    if "sent" in scope:
        scope["sent"].set()
        await scope["leave"].wait()
    return "served"


class Observation(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.engine = object()
        self.state = NS(
            engine_client=self.engine, openai_serving_completion=NS(engine_client=self.engine)
        )
        self.root = NS(state=self.state)
        self.observer = self.wrap()

    def wrap(self, app=echo):
        return observed.Observer(app, enabled=True, sample_sha256=PIN, engine=self.engine)

    def ordered(self, **kwargs):
        core = Core()
        self.engine = NS(engine_core=core)
        self.state.engine_client = self.state.openai_serving_completion.engine_client = self.engine
        return core, observed.Observer(
            completion,
            enabled=True,
            sample_sha256=PIN,
            engine=self.engine,
            observe_order=True,
            **kwargs,
        )

    def stopping(self):
        return self.ordered(stop_ids=[1, 2], model="alias", max_tokens=8)[1]

    async def stream(self, ob, *, first=22, last=2, prompt=10, alias="alias", **sampling):
        params = dict(
            ignore_eos=False,
            stop_token_ids=[2, 1],
            all_stop_token_ids={1, 2},
            eos_token_id=1,
            max_tokens=8,
            stop=[],
        )
        req = NS(
            request_id=f"private-{first}-{last}",
            prompt_token_ids=[10],
            sampling_params=NS(**{**params, **sampling}),
        )
        header = dict(id=f"cmpl-{first}-{last}", model=alias, object="text_completion")
        frames = [
            dict(
                header,
                choices=[
                    dict(
                        index=0, text="hidden answer", token_ids=[first], prompt_token_ids=[prompt]
                    )
                ],
            ),
            dict(header, choices=[dict(index=0, text="", token_ids=[last], finish_reason="stop")]),
            dict(
                header, choices=[], usage=dict(prompt_tokens=1, completion_tokens=2, total_tokens=3)
            ),
        ]
        raw = (
            b"".join(b"data: " + json.dumps(frame).encode() + b"\r\n\r\n" for frame in frames)
            + b"data: [DONE]\n\n"
        )

        def fragment(_, outgoing):
            # The ASGI write boundaries need not match the client reads or the SSE frames.
            outgoing[1]["body"] = raw[:3]
            outgoing[2]["body"] = raw[3:]

        await self.call(owner=ob, request=req, mutate=fragment)
        return raw

    async def test_stops_checked_on_submit_and_output_reparsed_only_at_drain(self):
        ob = self.stopping()
        for index, last in enumerate((1, 2)):
            ob.begin(index)
            with patch.object(observed.client, "_stream", side_effect=AssertionError):
                raw = await self.stream(ob, last=last)
            (row,) = ob.drain(index)
            self.assertEqual(row["stream_sha256"], sha256(raw).hexdigest())
            self.assertEqual(row["core_stop_sha256"], digest([1, 2]))
            expected = dict(answer_sha256=digest([22, last]), tokens=2, finish="stop", stop_id=last)
            self.assertEqual(row["output_sha256"], digest(expected))
            self.assertNotIn("hidden answer", repr([row, vars(ob)]))
        self.assertIs(ob.close(require_clean=True), completion)

    async def test_corrupt_response_discards_whole_segment_and_redacts_parser_error(self):
        ob = self.stopping()
        ob.begin(0)
        for first in (10, 11, 12):
            await self.stream(ob, first=first)
        # A parse error in the middle must not expose either surrounding stream.
        ob._streams[1][:] = b"data: hidden answer\n\n"
        with self.assertRaises(ValueError) as err:
            ob.drain(0)
        self.assertIsNone(err.exception.__context__)
        self.assertNotIn("hidden answer", repr([err.exception, vars(ob)]))
        with self.assertRaises(ValueError):
            ob.close(require_clean=True)
        self.assertNotIn("add_request_async", vars(self.engine.engine_core))

    async def test_sampling_and_wire_drift_are_independently_rejected(self):
        for options in (
            dict(ignore_eos=0),
            dict(ignore_eos=True),
            dict(max_tokens=7),
            dict(stop=["END"]),
            dict(stop_token_ids=[True, 2]),
            dict(stop_token_ids=[1, 1, 2]),
            dict(stop_token_ids=[2]),
            dict(eos_token_id=None),
            dict(eos_token_id=True),
            dict(eos_token_id=3),
            dict(all_stop_token_ids={1, 2, 3}),
            dict(all_stop_token_ids={True, 2}),
        ):
            ob = self.stopping()
            ob.begin(0)
            with self.assertRaises(ValueError):
                await self.stream(ob, **options)
            with self.assertRaises(ValueError):
                ob.drain(0)
            ob.close()
        for options in (dict(first=1), dict(last=3), dict(alias="foreign"), dict(prompt=11)):
            ob = self.stopping()
            ob.begin(0)
            await self.stream(ob, **options)
            with self.assertRaises(ValueError) as err:
                ob.drain(0)
            self.assertNotIn("hidden answer", repr([vars(ob), err.exception]))
            with self.assertRaises(ValueError):
                ob.drain(0)
            ob.close()

    async def test_stop_observer_requires_bound_inputs_and_enforces_per_response_limit(self):
        for settings in (
            dict(stop_ids=[1]),
            dict(stop_ids=[1, 1], model="a", max_tokens=1),
            dict(stop_ids=[1], model="a", max_tokens=True),
        ):
            with self.assertRaises(ValueError):
                self.ordered(**settings)
        with self.assertRaises(ValueError):
            observed.Observer(
                completion,
                enabled=True,
                sample_sha256=PIN,
                engine=self.engine,
                stop_ids=[1],
                model="a",
                max_tokens=2,
            )
        ob = self.stopping()
        ob.begin(0)
        with patch.object(observed, "LIMIT", 100), self.assertRaises(ValueError):
            await self.stream(ob)
        self.assertIs(ob.close(), completion)
        self.assertNotIn("hidden answer", repr(vars(ob)))

    async def test_independent_ingress_submit_ack_and_final_send_orders(self):
        core, ob = self.ordered()
        original = core.add_request_async
        self.assertNotIn("add_request_async", vars(core))
        ob.begin(0)
        self.assertNotEqual(core.add_request_async, original)
        self.assertIs(Core().add_request_async.__func__, original.__func__)
        specs, tasks = [], []
        for i in range(3):
            req = NS(
                request_id=f"private-{i}",
                prompt_token_ids=[10, i],
                submitted=asyncio.Event(),
                allow_ack=asyncio.Event(),
            )
            spec = dict(
                request=req,
                **{
                    k: asyncio.Event()
                    for k in ("entered", "admit", "acked", "finish", "sent", "leave")
                },
            )
            specs.append(spec)
            tasks.append(asyncio.create_task(self.call(str(i).encode(), owner=ob, **spec)))
            await asyncio.wait_for(spec["entered"].wait(), 1)
        submissions, replies, bodies = [2, 0, 1], [1, 2, 0], [2, 1, 0]
        for i in submissions:
            specs[i]["admit"].set()
            await asyncio.wait_for(specs[i]["request"].submitted.wait(), 1)
        for i in replies:
            specs[i]["request"].allow_ack.set()
            await asyncio.wait_for(specs[i]["acked"].wait(), 1)
        for i in bodies:
            specs[i]["finish"].set()
            await asyncio.wait_for(specs[i]["sent"].wait(), 1)
        # Application return order is deliberately different from final body order.
        for spec, task in zip(specs, tasks):
            spec["leave"].set()
            await task
        self.assertCountEqual(
            ob.drain(0),
            [
                dict(
                    expected(str(i).encode()),
                    ingress=i,
                    submit=submissions.index(i),
                    ack=replies.index(i),
                    complete=bodies.index(i),
                    core_input_sha256=digest([10, i]),
                    core_request_sha256=digest(f"private-{i}"),
                )
                for i in range(3)
            ],
        )
        self.assertNotIn("private-", repr(vars(ob._order)))
        ob.begin(1)
        await self.call(owner=ob, request=NS(request_id="fresh", prompt_token_ids=[123]))
        (row,) = ob.drain(1)
        self.assertEqual([row[k] for k in ("ingress", "submit", "ack", "complete")], [0] * 4)
        self.assertIs(ob.close(require_clean=True), completion)
        self.assertNotIn("add_request_async", vars(core))
        self.assertEqual(core.add_request_async, original)

    async def test_final_seal_rejects_late_traffic_and_always_restores_owned_hook(self):
        for fault in ("unsealed", "handler", "late"):
            core, ob = self.ordered()
            ob.begin(0)
            request = NS(request_id="private", prompt_token_ids=[10])
            await self.call(owner=ob, request=request)
            if fault != "unsealed":
                ob.drain(0)
            if fault == "late":
                # The application may catch this error outside the supervisor.
                with self.assertRaises(ValueError):
                    await core.add_request_async(request)
            elif fault == "handler":
                self.state.openai_serving_completion = NS(engine_client=self.engine)
            with self.assertRaises(ValueError):
                ob.close(require_clean=True)
            self.assertNotIn("add_request_async", vars(core))
            self.assertIs(ob.close(), completion)

    async def test_cancelled_submission_retains_no_order_proof(self):
        core, ob = self.ordered()
        ob.begin(0)
        request = NS(
            request_id="private",
            prompt_token_ids=[10],
            submitted=asyncio.Event(),
            allow_ack=asyncio.Event(),
        )
        pending = asyncio.create_task(self.call(owner=ob, request=request))
        await asyncio.wait_for(request.submitted.wait(), 1)
        pending.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await pending
        with self.assertRaises(ValueError):
            ob.drain(0)
        self.assertIs(ob.close(), completion)
        self.assertNotIn("add_request_async", vars(core))

    async def test_invisible_duplicate_failed_or_unsupported_submission(self):
        for data, opts in (
            ({}, dict(calls=0)),
            ({}, dict(calls=2)),
            ({}, dict(lost=True)),
            (dict(request_id=" "), {}),
            (dict(prompt_token_ids=[]), {}),
            (dict(prompt_token_ids=[True]), {}),
            (dict(prompt_token_ids=None), {}),
            (dict(error=True), {}),
            (dict(result=False), {}),
        ):
            core, ob = self.ordered()
            ob.begin(0)
            req = NS(**{**dict(request_id="private", prompt_token_ids=[2]), **data})
            with self.assertRaises((ValueError, RuntimeError)):
                await self.call(owner=ob, request=req, **opts)
            with self.assertRaises(ValueError):
                ob.drain(0)
            self.assertIs(ob.close(), completion)
            self.assertNotIn("add_request_async", vars(core))

    async def test_foreign_submission_and_reused_core_id_fail_closed(self):
        request = NS(request_id="same", prompt_token_ids=[1])
        for outside in (False, True):
            core, ob = self.ordered()
            ob.begin(0)
            await self.call(owner=ob, request=request)
            ob.drain(0)
            ob.begin(1)
            with self.assertRaises(ValueError):
                if outside:
                    await core.add_request_async(NS(request_id="foreign", prompt_token_ids=[2]))
                else:
                    await self.call(b"different", owner=ob, request=request)
            with self.assertRaises(ValueError):
                ob.drain(1)
            ob.close()
            self.assertNotIn("add_request_async", vars(core))

    async def test_refuse_hook_collisions_and_never_undo_a_foreign_method(self):
        core, ob = self.ordered()
        ob.begin(0)
        with self.assertRaises(ValueError):
            observed.Observer(
                completion, enabled=True, sample_sha256=PIN, engine=self.engine, observe_order=True
            )
        replacement = Core().add_request_async
        core.add_request_async = replacement
        with self.assertRaises(ValueError):
            await self.call(owner=ob)
        with self.assertRaises(ValueError):
            ob.close()
        self.assertIs(core.add_request_async, replacement)
        core, ob = self.ordered()
        ob.begin(0)
        self.engine.engine_core = Core()
        with self.assertRaises(ValueError):
            ob.close()
        self.assertNotIn("add_request_async", vars(core))

    async def call(
        self, tag=b"first", *, owner=None, method="POST", path="/v1/completions", mutate=None, **kw
    ):
        incoming = [
            dict(type="http.request", body=PROMPT[:7], more_body=True),
            dict(type="http.request", body=PROMPT[7:]),
        ]
        outgoing = [
            dict(
                type="http.response.start",
                status=200,
                headers=[(b"content-type", b"text/event-stream; charset=utf-8")],
            ),
            dict(type="http.response.body", body=b"data: " + tag, more_body=True),
            dict(type="http.response.body", body=b"\n\ndata: [DONE]\n\n"),
        ]
        if mutate:
            mutate(incoming, outgoing)
        sent = []

        async def receive():
            return incoming.pop(0)

        async def send(event):
            self.assertIs(event, outgoing[len(sent)])
            sent.append(event)

        scope = dict(type="http", method=method, path=path, app=self.root, events=outgoing, **kw)
        value = await (owner or self.observer)(scope, receive, send)
        self.assertEqual(value, "list" if method == "GET" else "served")
        self.assertEqual(len(incoming), 2 if method == "GET" else 0)
        self.assertEqual(sent, [] if method == "GET" else outgoing)

    async def test_transparent_disabled_mode_and_cleanup(self):
        args = ({}, object(), object())

        async def passthrough(*actual):
            self.assertEqual(actual, args)
            return 7

        disabled = observed.Observer(passthrough)
        self.assertEqual(await disabled(*args), 7)
        with self.assertRaises(ValueError):
            disabled.begin(0)
        for bad in (dict(engine=None), dict(enabled=1), dict(sample_sha256="0" * 64)):
            opts = dict(enabled=True, engine=self.engine, sample_sha256=PIN)
            with self.assertRaises(ValueError):
                observed.Observer(echo, **{**opts, **bad})
        self.assertIs(self.observer.close(), echo)
        self.assertIsNone(self.observer.sample_sha256)
        await self.call(path="/other")

    async def test_interleaved_requests_hash_wire_bytes_and_no_body_retention(self):
        await self.call(method="GET", path="/v1/models")
        self.observer.begin(0)
        ready, wait = asyncio.Event(), asyncio.Event()
        pending = asyncio.create_task(self.call(ready=ready, wait=wait))
        await ready.wait()
        await self.call(b"second")
        wait.set()
        await pending
        rows = self.observer.drain(0)
        self.assertCountEqual(rows, [expected(b"first"), expected(b"second")])
        self.assertNotIn("sensitive bytes", repr(vars(self.observer)))
        self.observer.begin(1)
        await self.call(b"third")
        self.assertEqual(self.observer.drain(1), [expected(b"third")])
        self.assertIs(self.observer.close(), echo)

    async def test_drain_can_wait_for_inflight_but_never_admit_more(self):
        for late in (False, True):
            ob = self.wrap()
            ob.begin(0)
            ready, wait = asyncio.Event(), asyncio.Event()
            pending = asyncio.create_task(self.call(owner=ob, ready=ready, wait=wait))
            await ready.wait()
            draining = asyncio.create_task(asyncio.to_thread(ob.drain, 0, timeout_s=2))

            async def waiting():
                while not ob._draining:
                    await asyncio.sleep(0)

            await asyncio.wait_for(waiting(), 1)
            if late:
                with self.assertRaises(ValueError):
                    await self.call(owner=ob, tag=b"late")
            wait.set()
            if late:
                with self.assertRaises(ValueError):
                    await pending
                with self.assertRaises(ValueError):
                    await draining
            else:
                await pending
                self.assertEqual(await draining, [expected(b"first")])
            self.assertIs(ob.close(), echo)

    async def test_ownership_before_and_after(self):
        for drift in (
            lambda: setattr(self.state, "engine_client", object()),
            lambda: setattr(self.state.openai_serving_completion, "engine_client", object()),
            lambda: setattr(self.state, "openai_serving_completion", NS(engine_client=self.engine)),
        ):
            ob = self.wrap()
            ob.begin(0)
            with self.assertRaises(ValueError):
                await self.call(owner=ob, after=drift)
            self.state.engine_client = self.engine
            self.state.openai_serving_completion = NS(engine_client=self.engine)
            with self.assertRaises(ValueError):
                ob.drain(0)
            self.assertIs(ob.close(), echo)
        with patch.object(observed.os, "getpid", return_value=-1), self.assertRaises(ValueError):
            self.observer.begin(0)

    async def test_duplicate_response_and_segment_reuse(self):
        for repeat in (True, False):
            ob = self.wrap()
            ob.begin(0)
            await self.call(owner=ob)
            ob.drain(0)
            if repeat:
                with self.assertRaises(ValueError):
                    ob.begin(0)
            else:
                ob.begin(1)
                with self.assertRaises(ValueError):
                    await self.call(owner=ob)
            self.assertIs(ob.close(), echo)

    async def test_cancellation_and_unfinished_write_cannot_be_drained(self):
        ob = self.wrap()
        ob.begin(0)
        ready, wait = asyncio.Event(), asyncio.Event()
        pending = asyncio.create_task(self.call(owner=ob, ready=ready, wait=wait))
        await ready.wait()
        with self.assertRaises(ValueError):
            ob.close()
        pending.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await pending
        with self.assertRaises(ValueError):
            ob.drain(0)
        self.assertIs(ob.close(), echo)

        async def swallow(scope, receive, send):
            try:
                await echo(scope, receive, send)
            except OSError:
                pass

        async def receive():
            return dict(type="http.request", body=PROMPT, more_body=next(parts))

        async def failed(event):
            if event["type"] == "http.response.body":
                raise OSError

        parts = iter([True, False])
        scope = dict(
            type="http",
            path="/v1/completions",
            method="POST",
            app=self.root,
            events=[
                dict(
                    type="http.response.start",
                    status=200,
                    headers=[(b"content-type", b"text/event-stream")],
                ),
                dict(type="http.response.body", body=b"uncommitted"),
            ],
        )
        ob = self.wrap(swallow)
        ob.begin(0)
        with self.assertRaises(ValueError):
            await ob(scope, receive, failed)
        with self.assertRaises(ValueError):
            ob.drain(0)
        self.assertIs(ob.close(), swallow)

    async def test_missing_oversized_foreign_or_invalid_events_fail_closed(self):
        with self.assertRaises(ValueError):
            await self.call()
        bad = [
            dict(path="/v1/chat/completions"),
            dict(mutate=lambda i, o: i[1].update(more_body=True)),
            dict(mutate=lambda i, o: i[1].update(body=b"x" * observed.LIMIT)),
            dict(mutate=lambda i, o: i[1].update(type="http.disconnect")),
            dict(mutate=lambda i, o: i[0].update(more_body=False)),
            dict(mutate=lambda i, o: o[0].update(status=503)),
            dict(mutate=lambda i, o: o[0].update(headers=[])),
            dict(mutate=lambda i, o: o[2].update(more_body=True)),
            dict(mutate=lambda i, o: o.extend([o[-1]])),
            dict(mutate=lambda i, o: o[1].update(body=b"x" * observed.LIMIT)),
        ]
        for kwargs in bad:
            ob = self.wrap()
            ob.begin(0)
            with self.assertRaises(ValueError):
                await self.call(owner=ob, **kwargs)
            with self.assertRaises(ValueError):
                ob.drain(0)
            self.assertIs(ob.close(), echo)

    async def test_limit_exception_and_empty_segment(self):
        self.observer.begin(0)
        with self.assertRaises(ValueError):
            self.observer.drain(0)
        ob = self.wrap()
        ob.begin(0)
        await self.call(owner=ob)
        with patch.object(observed, "ROWS", 1), self.assertRaises(ValueError):
            await self.call(owner=ob, tag=b"extra")

        def fail():
            raise RuntimeError

        ob = self.wrap()
        ob.begin(0)
        with self.assertRaises(RuntimeError):
            await self.call(owner=ob, after=fail)
        with self.assertRaises(ValueError):
            ob.drain(0)
