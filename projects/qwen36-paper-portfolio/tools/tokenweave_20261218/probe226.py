"""Private diagnostic. Trace the existing ADD path without delaying or resending."""
from functools import wraps
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
import struct
from threading import get_native_id, local
from time import monotonic_ns, thread_time_ns

CLIENT="fd6ca0cb7499b3086eef2fc57674b7ace56ef1c648f09e92e144b255b79018f8"
CORE="268bf40534a853812867ae8e80040f190983cb364b41182b55969aace20c93f5"
ROW=struct.Struct("<16sII5Q")
LIMIT=512


class Recorder:
    """One writer per side. Store only an opaque request tag, clocks, pid and tid."""
    def __init__(self, path):
        self.path=path
        self.buf=None
        self.count=0

    def add(self,rid,start,middle,end,cpu,finish_cpu):
        if self.buf is None:
            with self.path.open("x+b") as f:
                f.truncate(ROW.size*LIMIT)
                self.buf=mmap.mmap(f.fileno(),0)
        if self.count>=LIMIT:
            raise RuntimeError("trace overflow")
        ROW.pack_into(self.buf,self.count*ROW.size,sha256(rid.encode()).digest()[:16],
                      os.getpid(),get_native_id(),start,middle,end,cpu,finish_cpu)
        self.count+=1


def attach(client,engine,add,root):
    if getattr(client._send_input,"_seen226",False):
        return
    api,core=Recorder(root/"submit.bin"),Recorder(root/"decoded.bin")
    transmit=client._send_input
    message=client._send_input_message
    preprocess=engine.preprocess_add_request
    state=local()

    @wraps(message)
    def submit(self,*args,**kwargs):
        if getattr(state,"active",False):
            state.edge=monotonic_ns()
        return message(self,*args,**kwargs)

    @wraps(transmit)
    def send(self,request_type,request,*args,**kwargs):
        if request_type!=add:
            return transmit(self,request_type,request,*args,**kwargs)
        cpu=thread_time_ns()
        start=monotonic_ns()
        state.active=True
        state.edge=0
        try:
            result=transmit(self,request_type,request,*args,**kwargs)
            end=monotonic_ns()
        finally:
            state.active=False
        api.add(request.request_id,start,state.edge,end,cpu,thread_time_ns())
        return result

    @wraps(preprocess)
    def received(self,request):
        start=monotonic_ns()
        cpu=thread_time_ns()
        value=preprocess(self,request)
        core.add(request.request_id,start,start,monotonic_ns(),cpu,thread_time_ns())
        return value

    send._seen226=True
    client._send_input_message=submit
    client._send_input=send
    engine.preprocess_add_request=received


def register():
    if "q226_probe" not in os.getenv("VLLM_PLUGINS","").split(","):
        return
    from vllm.v1.engine import core,core_client
    import q221_probe
    for module,pin in [(core,CORE),(core_client,CLIENT)]:
        if sha256(Path(module.__file__).read_bytes()).hexdigest()!=pin:
            raise RuntimeError("unexpected engine code")
    file=Path(os.environ["Q226_TRACE"])
    def emit(rows):
        with file.open("a") as out:
            for row in rows:
                print(json.dumps(dict(row,pid=os.getpid()),sort_keys=True),file=out)
    add=core.EngineCoreRequestType.ADD
    attach(core_client.AsyncMPClient,core.EngineCoreProc,add,file.parent)
    q221_probe.attach(core.EngineCoreProc,add,emit)
