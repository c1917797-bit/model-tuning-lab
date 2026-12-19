"""Bounded API-side admission diagnostic plus an independent scheduler observer.

No response, historical ordering, scheduler mutation or artificial prompt keys.
Both HTTP arms remain freely submitted. Admission inside the server changes.
"""
from array import array
import asyncio
from functools import wraps
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

WAIT_MS = 750
FILES = {
    "vllm.v1.engine.async_llm":"52cbf404f1dbc99c6bebf4a50a7eb18ff842a1f53106a45f365523192d816be1",
    "vllm.v1.engine.core_client":"fd6ca0cb7499b3086eef2fc57674b7ace56ef1c648f09e92e144b255b79018f8",
    "vllm.v1.engine":"4e59828787634123026a6b424f48c21d691913dd338b59dd13f25fa260f2284b",
    "vllm.v1.core.sched.scheduler":"c1db45f3bbad3a875dd8638331b8870c4380ac1ab4734265ba5c863833a82884",
    "vllm.v1.engine.core":"268bf40534a853812867ae8e80040f190983cb364b41182b55969aace20c93f5",
}
API = tuple(FILES)[:3]
CORE = tuple(FILES)[3:]


def content(tokens):
    buf = array("I",tokens)
    if buf.itemsize!=4:
        raise RuntimeError("unsupported token width")
    if sys.byteorder!="little":
        buf.byteswap()
    return sha256(buf).hexdigest()


def identity(req):
    return sha256(req.request_id.encode()).hexdigest()


class Window:
    """One event loop, independent request tasks, one absolute deadline per wave."""

    def __init__(self,capacity,wait_ms=WAIT_MS):
        if capacity<1 or wait_ms<=0:
            raise ValueError("invalid wave capacity or deadline")
        self.capacity = capacity
        self.wait_ms = wait_ms
        self.loop = asyncio.get_running_loop()
        self.pending = {}
        self.timer = None
        self.wave = 0

    @staticmethod
    def permit(ticket,details):
        if not ticket.done():
            ticket.set_result(details)

    def flush(self,reason):
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        tickets = [(f,k,t) for f,(k,t) in self.pending.items() if not f.cancelled()]
        self.pending.clear()
        if not tickets:
            return
        self.wave += 1
        ready = time.monotonic_ns()
        # Stable ties preserve the original order. No task waits for another
        # task's send, output processor, engine step or generated result.
        ordered = sorted(enumerate(tickets),key=lambda p:p[1][1])
        for order,(arrival,(future,key,visible)) in enumerate(ordered):
            # Enqueue even the last caller's wake-up through the loop. A completed
            # Future would otherwise let that caller bypass its sorted position.
            self.loop.call_soon(self.permit,future,dict(wave=self.wave,size=len(ordered),arrival=arrival,
                                order=order,visible=visible,ready=ready,reason=reason,key=key))

    async def enter(self,key):
        if asyncio.get_running_loop() is not self.loop:
            raise RuntimeError("cross-loop API client")
        now = self.loop.time()
        if self.timer is not None and now>=self.deadline:
            self.flush("deadline")
        if not self.pending:
            self.deadline = now+self.wait_ms/1000
            self.timer = self.loop.call_at(self.deadline,self.flush,"deadline")
        future = self.loop.create_future()
        self.pending[future] = (key,time.monotonic_ns())
        if len(self.pending)>=self.capacity:
            self.flush("capacity")
        try:
            return await future
        finally:
            self.pending.pop(future,None)
            if not self.pending and self.timer is not None:
                self.timer.cancel()
                self.timer = None


def eligible(req,parent):
    return (parent is None and req.priority==0 and not req.resumable and not req.abort_immediately
            and req.session_id is None and req.sampling_params is not None
            and req.sampling_params.n==1 and req.pooling_params is None and req.lora_request is None
            and not req.mm_features and req.prompt_embeds is None and req.prompt_token_ids is not None)


def install_api(cls,record):
    old = cls._add_request
    if getattr(old,"_tw_wave",False):
        return

    @wraps(old)
    async def admit(self,request,prompt,parent_req,index,queue):
        if (type(self.engine_core).__name__!="AsyncMPClient" or not eligible(request,parent_req)
                or self.output_processor.has_request(request.request_id)):
            return await old(self,request,prompt,parent_req,index,queue)
        if not hasattr(self,"_tw_window"):
            cfg = getattr(getattr(self,"vllm_config",None),"scheduler_config",None)
            self._tw_window = Window(int(getattr(cfg,"max_num_seqs",128)))
        gate = self._tw_window
        ticket = await gate.enter(content(request.prompt_token_ids))
        rid = identity(request)
        dispatch = time.monotonic_ns()
        try:
            # Original check_admission, local registration, send and output channel.
            result = await old(self,request,prompt,parent_req,index,queue)
        except asyncio.CancelledError:
            # The outer generate() doesn't yet own its collector if this await
            # is cancelled. Only clean up a registration made by the native call.
            if self.output_processor.has_request(request.request_id):
                await self.abort(request.request_id,internal=True)
            raise
        record(dict(ticket,rid=rid,dispatch=dispatch,sent=time.monotonic_ns(),
                    priority=request.priority,capacity=gate.capacity))
        return result

    admit._tw_wave = True
    cls._add_request = admit


def install_scheduler(cls,record):
    old = cls.add_request
    if getattr(old,"_tw_wave_trace",False):
        return

    @wraps(old)
    def observe(self,request):
        result = old(self,request)
        # Native insertion is already complete. Never reorder or wait in core.
        if self.requests.get(request.request_id) is request and not request.resumable:
            record(dict(rid=identity(request),priority=request.priority,
                        queued=time.monotonic_ns(),tokens=len(request.prompt_token_ids or ())))
        return result

    observe._tw_wave_trace = True
    cls.add_request = observe


def recorder(directory,role,names):
    pins = {k:sha256(Path(sys.modules[k].__file__).read_bytes()).hexdigest() for k in names}
    if any(v!=FILES[k] for k,v in pins.items()):
        raise RuntimeError("unexpected serving API")
    pid = os.getpid()
    head = json.dumps(dict(role=role,pid=pid,source=sha256(Path(__file__).read_bytes()).hexdigest(),
                           pins=pins,wait_ms=WAIT_MS))
    file = None

    def record(data):
        nonlocal file
        if file is None:
            file = (directory/f"{role}-{pid}.jsonl").open("x",buffering=1)
            print(head,file=file)
        print(json.dumps(data,separators=(",",":")),file=file)
    return record


def register():
    if not os.getenv("Q38_WAVE"):
        return
    root = Path(os.environ["Q38_WAVE"])
    frame = sys._getframe()
    modules = set()
    while frame is not None:
        modules.add(frame.f_globals.get("__name__"))
        frame = frame.f_back
    name = multiprocessing.current_process().name
    if "vllm.v1.worker.worker_base" in modules:
        return
    if "vllm.v1.engine.core" in modules or name.startswith("EngineCore"):
        from vllm.v1.core.sched.scheduler import Scheduler
        install_scheduler(Scheduler,recorder(root,"core",CORE))
    elif name=="MainProcess" or "vllm.entrypoints.launchers.api_server.entry" in modules:
        from vllm.v1.engine.async_llm import AsyncLLM
        install_api(AsyncLLM,recorder(root,"api",API))
