"""Private one-socket trial. Block on the original receive instead of poll + receive.

Only the verified single ROUTER/DEALER path with no coordinator is eligible.
No batching window, extra message, reordering or request-dependent behavior.
"""
from functools import wraps
import json
import os
from pathlib import Path
from threading import get_native_id
from types import FunctionType


class Pending:
    def __init__(self, frames):
        self.frames = frames

    def recv_multipart(self, *, copy):
        if copy is not False or self.frames is None:
            raise RuntimeError("unexpected frame consumer")
        frames, self.frames = self.frames, None
        return frames


class Single:
    def __init__(self, module, root):
        self.module = module
        self.root = root
        self.socket = None

    def register(self, sock, flags):
        if self.socket is not None or flags != self.module.POLLIN:
            raise RuntimeError("expected one read socket")
        if sock.getsockopt(self.module.TYPE) != self.module.DEALER or sock.getsockopt(self.module.RCVTIMEO) != -1:
            raise RuntimeError("expected blocking DEALER")
        self.socket = sock
        with (self.root/"direct.json").open("x") as f:
            json.dump(dict(pid=os.getpid(), tid=get_native_id(), blocking=True, sockets=1), f)

    def poll(self):
        frames = self.socket.recv_multipart(copy=False)
        return [(Pending(frames), self.module.POLLIN)]


def attach(cls, root, probe):
    native = cls.process_input_sockets
    if getattr(native, "_direct288", False):
        return
    if getattr(native, "_socket287", False):
        raise RuntimeError("cannot combine independent receive trials")

    @wraps(native)
    def single(self, input_addresses, coord_input_address, *args, **kwargs):
        if coord_input_address is not None or len(input_addresses) != 1:
            return native(self, input_addresses, coord_input_address, *args, **kwargs)
        namespace = native.__globals__.copy()
        zmq = namespace["zmq"]

        class Local(probe.Proxy):
            def Poller(self):
                return Single(zmq, root)

        namespace["zmq"] = Local(zmq)
        method = FunctionType(native.__code__, namespace, native.__name__, native.__defaults__, native.__closure__)
        method.__kwdefaults__ = native.__kwdefaults__
        rec = probe.Recorder(root/"socket.bin")
        try:
            # S287's poll interval now contains actual receive. The next interval
            # covers consuming the already received frames, so compare their sum.
            read = probe.private_receiver(method, rec)
            return read(self, input_addresses, coord_input_address, *args, **kwargs)
        finally:
            if rec.buf is not None:
                rec.buf.close()

    single._direct288 = True
    cls.process_input_sockets = single


def register():
    names = os.getenv("VLLM_PLUGINS", "").split(",")
    if "q288_direct" not in names:
        return
    if "q226_probe" not in names or "q287_probe" in names:
        raise RuntimeError("requires only S226 as companion")
    import q226_probe
    import q287_probe
    from vllm.v1.engine import core
    q226_probe.register()
    attach(core.EngineCoreProc, Path(os.environ["Q226_TRACE"]).parent, q287_probe)
