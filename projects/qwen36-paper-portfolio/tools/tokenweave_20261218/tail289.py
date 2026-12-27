"""S289: nonblocking receive only during the first engine step of a burst."""
from functools import wraps
import mmap
import os
from pathlib import Path
import struct
from types import FunctionType

ROW = struct.Struct("<3Q")


def phase(cls):
    step = cls._process_engine_step
    if getattr(step, "_phase289", False):
        return

    @wraps(step)
    def advance(self):
        running, waiting = self.scheduler.get_request_counts()
        if running or not waiting:
            return step(self)
        self._active289 = True
        try:
            return step(self)
        finally:
            self._active289 = False

    advance._phase289 = True
    cls._process_engine_step = advance


def private(module, root, engine, direct, probe, stats):
    class Tail(direct.Single):
        def __init__(self):
            super().__init__(module, root)
            self.base = module.Poller()
            self.hits = self.empty = self.native = 0

        def register(self, sock, flags):
            super().register(sock, flags)
            return self.base.register(sock, flags)

        def poll(self):
            if getattr(engine, "_active289", False):
                try:
                    frames = self.socket.recv_multipart(copy=False, flags=module.DONTWAIT)
                except module.Again:
                    self.empty += 1
                else:
                    self.hits += 1
                    ROW.pack_into(stats, 0, self.hits, self.empty, self.native)
                    return [(direct.Pending(frames), module.POLLIN)]
            self.native += 1
            ROW.pack_into(stats, 0, self.hits, self.empty, self.native)
            return self.base.poll()

    class Local(probe.Proxy):
        def Poller(self):
            return Tail()

    return Local(module)


def attach(cls, root, direct, probe):
    native = cls.process_input_sockets
    if getattr(native, "_tail289", False):
        return
    if getattr(native, "_socket287", False) or getattr(native, "_direct288", False):
        raise RuntimeError("another receive trial is active")

    @wraps(native)
    def receive(self, input_addresses, coord_input_address, *args, **kwargs):
        if coord_input_address is not None or len(input_addresses) != 1:
            return native(self, input_addresses, coord_input_address, *args, **kwargs)
        namespace = native.__globals__.copy()
        with (root/"tail.bin").open("x+b") as f:
            f.truncate(ROW.size)
            with mmap.mmap(f.fileno(), 0) as stats:
                namespace["zmq"] = private(namespace["zmq"], root, self, direct, probe, stats)
                method = FunctionType(native.__code__, namespace, native.__name__, native.__defaults__,
                                      native.__closure__)
                method.__kwdefaults__ = native.__kwdefaults__
                rec = probe.Recorder(root/"socket.bin")
                try:
                    read = probe.private_receiver(method, rec)
                    return read(self, input_addresses, coord_input_address, *args, **kwargs)
                finally:
                    if rec.buf is not None:
                        rec.buf.close()

    receive._tail289 = True
    cls.process_input_sockets = receive
    phase(cls)


def register():
    names = os.getenv("VLLM_PLUGINS", "").split(",")
    if "q289_tail" not in names:
        return
    if "q226_probe" not in names or set(names) & {"q287_probe", "q288_direct"}:
        raise RuntimeError("requires S226 alone")
    import q226_probe
    import q287_probe
    import q288_direct
    from vllm.v1.engine import core
    q226_probe.register()
    attach(core.EngineCoreProc, Path(os.environ["Q226_TRACE"]).parent, q288_direct, q287_probe)
