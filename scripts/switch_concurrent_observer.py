"""Opt-in ASGI body fingerprints for one independently owned serving activation.

The application still owns all reads and writes. The client checks SSE semantics.
No framework import, listener, global registration or retention of message bodies.
"""

from contextvars import ContextVar
from functools import wraps
from hashlib import sha256
import inspect
import json
import os
import re
import threading


LIMIT = 2 * 1024 * 1024
ROWS = 357
_SUBMIT = "add_request_async"
# A context copied to a long-lived engine task must never retain inputs or the app.
_TICKET = ContextVar("switch_concurrent_asgi_ticket", default=None)


def _digest(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


class _Order:
    """Observe the frontend's calls into its engine client, never scheduler order."""

    def __init__(self, owner):
        self.owner = owner
        self.core = getattr(owner._engine, "engine_core", None)
        self.original = getattr(self.core, _SUBMIT, None)
        owner._check(
            inspect.ismethod(self.original)
            and inspect.iscoroutinefunction(self.original)
            and self.original.__self__ is self.core
            and hasattr(self.core, "__dict__")
            and _SUBMIT not in vars(self.core)
        )
        self.calls, self.used = {}, set()
        self.hook = None

    def intact(self):
        return (
            getattr(self.owner._engine, "engine_core", None) is self.core
            and getattr(type(self.core), _SUBMIT, None) is self.original.__func__
            and (
                _SUBMIT not in vars(self.core)
                if self.hook is None
                else vars(self.core).get(_SUBMIT) is self.hook
                and getattr(self.core, _SUBMIT, None) is self.hook
            )
        )

    def begin(self):
        self.counts = dict.fromkeys(("ingress", "submit", "ack", "complete"), 0)
        if self.hook is not None:
            return
        owner = self.owner

        @wraps(self.original)
        async def submit(request):
            with owner._lock:
                owner._guard()
                ticket = _TICKET.get()
                exchange = self.calls.get(ticket)
                owner._check(exchange is not None and exchange.consumed and not exchange.finished)
                rid = getattr(request, "request_id", None)
                ids = getattr(request, "prompt_token_ids", None)
                owner._check(
                    type(rid) is str
                    and rid.strip()
                    and len(rid) <= 4096
                    and type(ids) in (list, tuple)
                    and 0 < len(ids) <= LIMIT
                    and all(type(i) is int and 0 <= i < 2**31 for i in ids)
                )
                pin = _digest(rid)
                owner._check(pin not in self.used)
                self.used.add(pin)
                exchange.order.update(core_input_sha256=_digest(list(ids)), core_request_sha256=pin)
                self.mark(exchange, "submit")
            try:
                result = await self.original(request)
            except BaseException:
                with owner._lock:
                    owner._failed = True
                raise
            with owner._lock:
                owner._guard()
                owner._check(
                    result is None and self.calls.get(ticket) is exchange and not exchange.finished
                )
                self.mark(exchange, "ack")
            return result

        # Shadow a normal bound method on exactly this core, never on its class.
        owner._check(vars(self.core).setdefault(_SUBMIT, submit) is submit)
        self.hook = submit
        owner._check(self.intact())

    def mark(self, exchange, name):
        self.owner._check(name not in exchange.order)
        exchange.order[name] = self.counts[name]
        self.counts[name] += 1

    def close(self):
        clean = self.intact() and not self.calls
        if self.hook is not None and vars(self.core).get(_SUBMIT) is self.hook:
            del vars(self.core)[_SUBMIT]
        return clean and getattr(self.core, _SUBMIT, None) == self.original


class _Exchange:
    def __init__(self, check):
        self.check = check
        self.request, self.response = sha256(), sha256()
        self.received = self.sent = 0
        self.consumed = self.started = self.finished = self.sending = False
        self.order = {}

    def _body(self, event, dest, size):
        part = event.get("body", b"")
        self.check(type(part) is bytes and type(event.get("more_body", False)) is bool)
        size += len(part)
        self.check(size <= LIMIT)
        dest.update(part)
        return size

    def receive(self, event):
        if event.get("type") == "http.disconnect":
            self.check(self.finished)
            return
        self.check(event.get("type") == "http.request" and not self.consumed)
        self.received = self._body(event, self.request, self.received)
        self.consumed = not event.get("more_body", False)

    def send(self, event):
        self.check(not self.sending)
        self.sending = True
        if not self.started:
            self.check(
                self.consumed
                and self.received
                and event.get("type") == "http.response.start"
                and type(event.get("status")) is int
                and event.get("status") == 200
                and not event.get("trailers")
            )
            headers = event.get("headers", ())
            types = [
                v.split(b";")[0].strip().lower() for k, v in headers if k.lower() == b"content-type"
            ]
            self.check(types == [b"text/event-stream"])
            self.started = True
        else:
            self.check(not self.finished and event.get("type") == "http.response.body")
            self.sent = self._body(event, self.response, self.sent)
            self.finished = not event.get("more_body", False)

    def result(self):
        self.check(self.finished and self.sent and not self.sending)
        return dict(
            request_body_sha256=self.request.hexdigest(),
            stream_sha256=self.response.hexdigest(),
            **self.order,
        )


class Observer:
    """Wrap one live app in memory. Drain every segment only after its calls return."""

    def __init__(self, app, *, enabled=False, sample_sha256=None, engine=None, observe_order=False):
        if (
            not callable(app)
            or type(enabled) is not bool
            or type(observe_order) is not bool
            or enabled
            and not (
                engine is not None
                and type(sample_sha256) is str
                and re.fullmatch("[0-9a-f]{64}", sample_sha256)
                and sample_sha256 != "0" * 64
            )
        ):
            raise ValueError("unbound serving observer")
        self._app, self._enabled = app, enabled
        self._pid = os.getpid()
        self._sample = sample_sha256 if enabled else None
        self._engine = engine if enabled else None
        self._lock = threading.Condition()
        self._root = self._handler = self._segment = None
        self._active = self._next = 0
        self._failed = self._draining = False
        self._rows, self._seen = [], set()
        self._order = _Order(self) if enabled and observe_order else None

    @property
    def sample_sha256(self):
        return self._sample

    def _check(self, ok):
        if not ok:
            self._failed = True
            raise ValueError("invalid or interrupted serving observation")

    def _guard(self, scope=None):
        self._check(self._enabled and not self._failed and os.getpid() == self._pid)
        if self._order is not None:
            self._check(self._order.intact())
        if scope is not None:
            root = scope.get("app")
            self._check(root is not None and (self._root is None or self._root is root))
            self._root = root
        if self._root is not None:
            state = getattr(self._root, "state", None)
            handler = getattr(state, "openai_serving_completion", None)
            self._check(
                getattr(state, "engine_client", None) is self._engine
                and getattr(handler, "engine_client", None) is self._engine
                and (self._handler is None or self._handler is handler)
            )
            self._handler = handler

    def begin(self, index):
        with self._lock:
            self._guard()
            self._check(
                not self._active
                and self._segment is None
                and type(index) is int
                and index == self._next <= 10
            )
            if self._order is not None:
                self._order.begin()
            self._segment = index

    def drain(self, index, *, timeout_s=0):
        with self._lock:
            self._guard()
            self._check(
                type(index) is int
                and index == self._segment
                and not self._draining
                and type(timeout_s) in (float, int)
                and 0 <= timeout_s <= 3600
            )
            self._draining = True
            try:
                # The supervisor, never the application's event loop, waits here.
                self._check(self._lock.wait_for(lambda: not self._active, timeout_s))
                self._guard()
                self._check(self._rows)
                if self._order is not None:
                    self._check(
                        not self._order.calls
                        and set(self._order.counts.values()) == {len(self._rows)}
                    )
            finally:
                self._draining = False
            self._next += 1
            self._segment = None
            rows, self._rows = self._rows, []
            return rows

    def close(self, *, require_clean=False):
        """Restore first. A successful owner must also reject late traffic or an unsealed segment."""
        with self._lock:
            self._check(os.getpid() == self._pid and not self._active and not self._draining)
            clean = self._next > 0 and self._segment is None and not self._rows
            if require_clean:
                try:
                    self._guard()
                except ValueError:
                    clean = False
            restored = self._order is None or self._order.close()
            self._order = None
            self._enabled = False
            self._sample = self._engine = self._root = self._handler = self._segment = None
            self._rows.clear()
            self._seen.clear()
            self._check(restored and type(require_clean) is bool and (not require_clean or clean))
            return self._app

    async def __call__(self, scope, receive, send):
        with self._lock:
            app = self._app
            skip = not self._enabled or scope.get("type") == "lifespan"
            if not skip:
                self._guard(scope)
                self._check(scope.get("type") == "http" and not self._draining)
                route = scope.get("method"), scope.get("path")
                listing = route == ("GET", "/v1/models")
                self._check(
                    listing
                    or (
                        route == ("POST", "/v1/completions")
                        and self._segment is not None
                        and len(self._rows) + self._active < ROWS
                    )
                )
                self._active += 1
                exchange = _Exchange(self._check)
                order = self._order if not listing else None
                if order is not None:
                    ticket = object()
                    order.mark(exchange, "ingress")
                    order.calls[ticket] = exchange
        if skip:
            return await app(scope, receive, send)

        async def read():
            event = await receive()
            with self._lock:
                self._guard(scope)
                exchange.receive(event)
            return event

        async def write(event):
            with self._lock:
                self._guard(scope)
                exchange.send(event)
            try:
                await send(event)
                with self._lock:
                    self._guard(scope)
                    exchange.sending = False
                    if order is not None and exchange.finished:
                        self._check("ack" in exchange.order)
                        order.mark(exchange, "complete")
            except BaseException:
                with self._lock:
                    self._failed = True
                raise

        token = _TICKET.set(ticket if order is not None else None)
        try:
            result = await app(scope, receive, send) if listing else await app(scope, read, write)
            with self._lock:
                self._guard(scope)
                if not listing:
                    row = exchange.result()
                    pin = row["stream_sha256"]
                    self._check(pin not in self._seen)
                    self._seen.add(pin)
                    self._rows.append(row)
            return result
        except BaseException:
            with self._lock:
                self._failed = True
            raise
        finally:
            _TICKET.reset(token)
            with self._lock:
                if order is not None:
                    del order.calls[ticket]
                self._active -= 1
                self._lock.notify_all()
