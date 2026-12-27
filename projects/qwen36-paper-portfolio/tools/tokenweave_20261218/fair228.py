"""Diagnostic only. Shorten Python thread switching just for the idle-to-busy step."""
from functools import wraps
from hashlib import sha256
import mmap
import os
from pathlib import Path
import struct
import sys
import time

CORE="268bf40534a853812867ae8e80040f190983cb364b41182b55969aace20c93f5"
ROW=struct.Struct("<IIQQddd")
TARGET=0.00025
LIMIT=64


def attach(cls,emit,rt=sys):
    step=cls._process_engine_step
    if getattr(step,"_fair228",False):
        return

    @wraps(step)
    def advance(self):
        running,waiting=self.scheduler.get_request_counts()
        if running or not waiting:
            return step(self)
        before=rt.getswitchinterval()
        if before<=TARGET:
            raise RuntimeError("no interval change")
        start=time.monotonic_ns()
        try:
            rt.setswitchinterval(TARGET)
            effective=rt.getswitchinterval()
            result=step(self)
        finally:
            rt.setswitchinterval(before)
        emit(os.getpid(),waiting,start,time.monotonic_ns(),before,effective,rt.getswitchinterval())
        return result

    advance._fair228=True
    cls._process_engine_step=advance


def register():
    if "q228_fair" not in os.getenv("VLLM_PLUGINS","").split(","):
        return
    from vllm.v1.engine import core
    if sha256(Path(core.__file__).read_bytes()).hexdigest()!=CORE:
        raise RuntimeError("wrong engine")
    # Open only in EngineCore, not during plugin discovery.
    buf=None
    n=0

    def emit(*values):
        nonlocal n,buf
        if buf is None:
            with Path(os.environ["Q226_TRACE"]).with_name("switch.bin").open("x+b") as out:
                out.truncate(ROW.size*LIMIT)
                buf=mmap.mmap(out.fileno(),0)
        if n>=LIMIT:
            raise RuntimeError("extra waves")
        ROW.pack_into(buf,n*ROW.size,*values)
        n+=1

    attach(core.EngineCoreProc,emit)


def verify(root,waves):
    path=root/"switch.bin"
    raw=path.read_bytes()
    if len(raw)!=ROW.size*LIMIT or path.is_symlink() or not 0<waves<LIMIT:
        raise ValueError("invalid trace")
    events=[x for x in ROW.iter_unpack(raw) if x[0]]
    if (len(events) not in (waves,waves+1) or len({x[0] for x in events})!=1
            or any(raw[len(events)*ROW.size:])):
        raise ValueError("incomplete")
    prev=0
    for pid,n,start,end,before,active,after in events:
        if not (0<n<=32 and prev<start<end and before==after>TARGET and abs(active-TARGET)<1e-10):
            raise ValueError("switch not restored")
        prev=end
    return dict(pid=pid,events=len(events),before=before,active=active,restored=after,
                waiting=[x[1] for x in events],sha256=sha256(raw).hexdigest())
