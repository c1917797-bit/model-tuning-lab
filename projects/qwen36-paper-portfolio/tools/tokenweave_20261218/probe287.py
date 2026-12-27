"""Time the single-input EngineCore receiver in a private S226 diagnostic.

poll measures the application's blocking call through its return to Python.
It does not tell when a message first became readable in the kernel.
"""
from functools import wraps
from hashlib import sha256
import mmap
import os
from pathlib import Path
import struct
from threading import get_native_id
from time import monotonic_ns, thread_time_ns
from types import FunctionType


ROW = struct.Struct("<16sII12Q")
LIMIT = 512


def timed(fn, *args, **kwargs):
    wall0 = monotonic_ns()
    cpu0 = thread_time_ns()
    result = fn(*args, **kwargs)
    cpu1 = thread_time_ns()
    wall1 = monotonic_ns()
    return result, (wall0, wall1, cpu0, cpu1)


class Recorder:
    """One reader thread. Save only completed ADD observations in wire order."""

    def __init__(self, path):
        self.path = path
        self.buf = None
        self.count = 0
        self.received = None

    def record(self, request_id, decoded):
        if self.received is None:
            raise RuntimeError("ADD without a matching poll and receive")
        if self.buf is None:
            with self.path.open("x+b") as f:
                f.truncate(ROW.size * LIMIT)
                self.buf = mmap.mmap(f.fileno(), 0)
        if self.count >= LIMIT:
            raise RuntimeError("socket trace overflow")
        tag = sha256(request_id.encode()).digest()[:16]
        ROW.pack_into(self.buf, self.count * ROW.size, tag, os.getpid(),
                      get_native_id(), *self.received, *decoded)
        self.count += 1
        self.received = None


class Proxy:
    def __init__(self, original):
        self.original = original

    def __getattr__(self, name):
        return getattr(self.original, name)


def private_receiver(fn, recorder):
    """Clone the method's globals for this invocation, retaining the native loop."""
    namespace = fn.__globals__.copy()
    zmq = namespace["zmq"]
    decoder = namespace["MsgpackDecoder"]
    request = namespace["EngineCoreRequest"]

    class Readable(Proxy):
        def __init__(self, sock, polled):
            super().__init__(sock)
            self.polled = polled

        def recv_multipart(self, *args, **kwargs):
            if self.polled is None:
                raise RuntimeError("duplicate receive in a single poll")
            frames, stamp = timed(self.original.recv_multipart, *args, **kwargs)
            recorder.received = self.polled + stamp
            self.polled = None
            return frames

    class Poller(Proxy):
        def poll(self, *args, **kwargs):
            # A control message may have used the preceding receive.
            recorder.received = None
            events, stamp = timed(self.original.poll, *args, **kwargs)
            if not events:
                return events
            (sock, flags), = events
            return [(Readable(sock, stamp), flags)]

    class Module(Proxy):
        def Poller(self, *args, **kwargs):
            return Poller(zmq.Poller(*args, **kwargs))

    class AddDecoder(Proxy):
        def decode(self, *args, **kwargs):
            req, stamp = timed(self.original.decode, *args, **kwargs)
            recorder.record(req.request_id, stamp)
            return req

    def make_decoder(*args, **kwargs):
        value = decoder(*args, **kwargs)
        return AddDecoder(value) if args and args[0] is request else value

    namespace.update(zmq=Module(zmq), MsgpackDecoder=make_decoder)
    private = FunctionType(fn.__code__, namespace, fn.__name__, fn.__defaults__, fn.__closure__)
    private.__kwdefaults__ = fn.__kwdefaults__
    return private


def attach(cls, root):
    native = cls.process_input_sockets
    if getattr(native, "_socket287", False):
        return

    @wraps(native)
    def receive(self, input_addresses, coord_input_address, *args, **kwargs):
        if coord_input_address is not None or len(input_addresses) != 1:
            return native(self, input_addresses, coord_input_address, *args, **kwargs)
        recorder = Recorder(root / "socket.bin")
        try:
            read = private_receiver(native, recorder)
            return read(self, input_addresses, coord_input_address, *args, **kwargs)
        finally:
            if recorder.buf is not None:
                recorder.buf.close()

    receive._socket287 = True
    cls.process_input_sockets = receive


def register():
    names = os.getenv("VLLM_PLUGINS", "").split(",")
    if "q287_probe" not in names:
        return
    if "q226_probe" not in names:
        raise RuntimeError("socket probe requires q226_probe")
    import q226_probe
    from vllm.v1.engine import core

    # S226 verifies the pinned engine and client bytes and attaches S221.
    q226_probe.register()
    attach(core.EngineCoreProc, Path(os.environ["Q226_TRACE"]).parent)
