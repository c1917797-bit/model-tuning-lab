"""Private S333. Timestamp existing rc4 receive attempts without a new socket call.

Every file holds LIMIT rows (opaque ADD tag, PID, native thread, six uint64).
Rows not written are zero. All clocks are monotonic_ns in this host namespace.
api: enter add_request_async, send enter/exit, future done (2 unknown), normal exit, 0
recv: poll enter/exit, preprocess enter/exit, _put, route (native 0, hit 1, Again 2)
pop: _get, drain serial, 0,0,0,0
step: drain serial, drain enter/exit, step enter/exit, ADD count; first ADD tag only.
"""
from collections import deque
from contextvars import ContextVar
from functools import wraps
from hashlib import sha256
import mmap
import os
from pathlib import Path
import struct
from threading import get_native_id, local
from time import monotonic_ns
from types import FunctionType

CLIENT = "fd6ca0cb7499b3086eef2fc57674b7ace56ef1c648f09e92e144b255b79018f8"
CORE = "268bf40534a853812867ae8e80040f190983cb364b41182b55969aace20c93f5"
INTAKE = "972e4fddae97596b31680c0883bbe46bad4d4f36f617dcd7bd4c4f226059d823"
ROW = struct.Struct("<16sII6Q")
LIMIT = 1024


def tag(req):
    return sha256(req.request_id.encode()).digest()[:16]


class Records:
    def __init__(self, root, kind):
        with (root / ("q333_" + kind + ".bin")).open("x+b") as queue:
            queue.truncate(ROW.size * LIMIT)
            self.buf = mmap.mmap(queue.fileno(), 0)
        self.count = 0

    def write(self, key, *values):
        if self.count >= LIMIT:
            raise RuntimeError("q333 trace overflow")
        ROW.pack_into(self.buf, self.count * ROW.size, key, os.getpid(), get_native_id(), *values)
        self.count += 1


def observe_client(client, add, root):
    original, transmit = client.add_request_async, client._send_input
    task = ContextVar("q333", default=None)
    records = None

    @wraps(original)
    async def submit(self, request, *args, **kwargs):
        nonlocal records
        if records is None:
            records = Records(root, "api")
        state = [monotonic_ns(), 0, 0, 2]
        token = task.set(state)
        try:
            value = await original(self, request, *args, **kwargs)
            end = monotonic_ns()
            if not state[1]:
                raise RuntimeError("q333 ADD without send")
            records.write(tag(request), *state, end, 0)
            return value
        finally:
            task.reset(token)

    @wraps(transmit)
    def send(self, request_type, request, *args, **kwargs):
        if request_type != add:
            return transmit(self, request_type, request, *args, **kwargs)
        state = task.get()
        if state is None or state[1]:
            raise RuntimeError("q333 unmatched ADD submission")
        state[1] = monotonic_ns()
        value = transmit(self, request_type, request, *args, **kwargs)
        state[2] = monotonic_ns()
        done = getattr(value, "done", None)
        if callable(done):
            state[3] = int(done())
        return value

    client.add_request_async, client._send_input = submit, send


def observed_factory(factory, wire):
    """Wrap only rc4's per-engine poll and the socket reference for its DONTWAIT attempt."""
    def instrument(zmq, engine, state):
        module = factory(zmq, engine, state)
        make = module.Poller

        class Attempt:
            def __init__(self, sock):
                self.sock = sock

            def recv_multipart(self, *args, **kwargs):
                try:
                    value = self.sock.recv_multipart(*args, **kwargs)
                except zmq.Again:
                    wire.route = 2
                    raise
                wire.route = 1
                return value

        def create(*args, **kwargs):
            obj = make(*args, **kwargs)
            register, poll = obj.register, obj.poll

            def bind(*a, **k):
                result = register(*a, **k)
                if obj.sock is not None:
                    obj.sock = Attempt(obj.sock)
                return result

            def wait(*a, **k):
                wire.route = 0
                wire.start = monotonic_ns()
                events = poll(*a, **k)
                wire.end = monotonic_ns()
                return events

            obj.register, obj.poll = bind, wait
            return obj

        module.Poller = create
        return module
    return instrument


class Timeline:
    def __init__(self, root, queue, add, wire):
        self.recv = Records(root, "recv")
        self.pop = Records(root, "pop")
        self.step = Records(root, "step")
        self.serial = 0
        self.current = None
        pending = deque()
        with queue.mutex:
            if any(item[0] == add for item in queue.queue):
                raise RuntimeError("q333 late queue attachment")
            put, get = queue._put, queue._get

            def push(item):
                result = put(item)
                if item[0] == add:
                    at = monotonic_ns()
                    key, start, end = wire.prepared
                    wire.prepared = None
                    pending.append(key)
                    self.recv.write(key, wire.start, wire.end, start, end, at, wire.route)
                return result

            def pull():
                item = get()
                if item[0] == add:
                    at = monotonic_ns()
                    key = pending.popleft()
                    if self.current is None:
                        self.current = [key, 0]
                    self.current[1] += 1
                    self.pop.write(key, at, self.serial, 0, 0, 0, 0)
                return item

            queue._put, queue._get = push, pull


def attach(client, engine, add, root):
    if getattr(engine.run_busy_loop, "_q333", False):
        return
    receive = engine.process_input_sockets
    if not getattr(receive, "_weave_receiver", False):
        raise RuntimeError("q333 requires registered rc4 intake")
    wire = local()
    env = receive.__globals__.copy()
    env["_private_zmq"] = observed_factory(env["_private_zmq"], wire)
    private = FunctionType(receive.__code__, env, receive.__name__, receive.__defaults__, receive.__closure__)
    private.__kwdefaults__ = receive.__kwdefaults__
    private.__dict__.update(receive.__dict__)
    pre, loop = engine.preprocess_add_request, engine.run_busy_loop
    drain, step = engine._process_input_queue, engine._process_engine_step

    @wraps(pre)
    def prepare(self, request):
        start = monotonic_ns()
        value = pre(self, request)
        end = monotonic_ns()
        wire.prepared = tag(request), start, end
        return value

    @wraps(loop)
    def run(self, *a, **k):
        self._timeline333 = Timeline(root, self.input_queue, add, wire)
        return loop(self, *a, **k)

    @wraps(drain)
    def poll(self):
        t = self._timeline333
        if t.current is not None:
            raise RuntimeError("q333 missing step")
        t.serial += 1
        t.start = monotonic_ns()
        result = drain(self)
        t.end = monotonic_ns()
        return result

    @wraps(step)
    def advance(self):
        t = self._timeline333
        if t.current is None:
            return step(self)
        start = monotonic_ns()
        result = step(self)
        end = monotonic_ns()
        key, count = t.current
        t.step.write(key, t.serial, t.start, t.end, start, end, count)
        t.current = None
        return result

    observe_client(client, add, root)
    run._q333 = True
    engine.process_input_sockets = private
    engine.preprocess_add_request = prepare
    engine.run_busy_loop = run
    engine._process_input_queue = poll
    engine._process_engine_step = advance


def register():
    names = {x.strip() for x in os.environ.get("VLLM_PLUGINS", "").split(",")}
    if "q333_probe" not in names:
        return
    if "q38_weave" not in names:
        raise RuntimeError("q333 requires q38_weave")
    import q38_weave
    q38_weave.register()
    from q38_weave import intake
    from vllm.v1.engine import core, core_client
    for module, pin in ((core, CORE), (core_client, CLIENT), (intake, INTAKE)):
        if sha256(Path(module.__file__).read_bytes()).hexdigest() != pin:
            raise RuntimeError("q333 unexpected dependency")
    root = Path(os.environ["Q333_TRACE"])
    if not root.is_absolute() or not root.is_dir() or root.is_symlink() or root.stat().st_mode & 0o077:
        raise RuntimeError("q333 needs private directory")
    attach(core_client.AsyncMPClient, core.EngineCoreProc, core.EngineCoreRequestType.ADD, root)
