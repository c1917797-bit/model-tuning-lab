"""Experimental online admission for homogeneous bursts of long, greedy text.

No model output, stored order, key table, client or engine change. Only a
full group is sorted. An incomplete burst retains arrival order. API-side
admission is part of the treatment and its latency must be counted.
"""
from array import array
import asyncio
from functools import wraps
from hashlib import sha256
import multiprocessing
import sys


def content(ids):
    data = array("I", ids)
    if data.itemsize != 4:
        raise ValueError("unexpected token width")
    if sys.byteorder != "little":
        data.byteswap()
    return sha256(data).digest()


def group(req, parent, budget):
    sp = req.sampling_params
    ids = req.prompt_token_ids
    if (parent is not None or req.priority or req.resumable or req.abort_immediately
            or req.session_id is not None or req.pooling_params is not None
            or req.lora_request is not None or req.cache_salt is not None
            or req.mm_features or req.prompt_embeds is not None
            or getattr(req, "prompt_is_token_ids", None) is not None
            or req.trace_headers or sp is None or sp.n != 1 or sp.temperature != 0
            or not ids or budget <= 0 or len(ids) < 2 * budget):
        return None
    return (len(ids), req.client_index, req.data_parallel_rank, req.current_wave,
            sp.max_tokens, sp.ignore_eos)


class Admission:
    """One event loop and at most one bounded set of pending requests."""

    def __init__(self, capacity, gap=.080, limit=.640):
        if not (1 < capacity <= 32 and 0 < gap <= limit <= 1):
            raise ValueError("admission bounds")
        self.loop = asyncio.get_running_loop()
        self.capacity, self.gap, self.limit = capacity, gap, limit
        self.pending = {}
        self.timer = self.key = None
        self.deadline = self.expires = 0.
        self.full = self.partial = self.waking = 0

    @staticmethod
    def permit(ticket):
        if not ticket.done():
            ticket.set_result(None)

    def _wake(self, ticket):
        self.permit(ticket)
        self.loop.call_soon(self._settled)

    def _settled(self):
        self.waking -= 1

    async def follow(self):
        # Join the same wake list after any already released or pending group.
        # Do not let a later same-priority bypass enter the engine first.
        if self.pending:
            self.flush()
        if self.waking:
            ticket = self.loop.create_future()
            self.waking += 1
            self.loop.call_soon(self._wake, ticket)
            await ticket

    def flush(self):
        if self.timer:
            self.timer.cancel()
            self.timer = None
        seq = [(f, value) for f, value in self.pending.items() if not f.cancelled()]
        self.pending.clear()
        self.key = None
        if not seq:
            return
        if len(seq) == self.capacity:
            seq.sort(key=lambda pair: pair[1])
            self.full += 1
        else:
            self.partial += 1
        # Always queue the wakeup of the last arrival as well. If it sees a
        # completed future in enter(), it can bypass all previous waiters.
        self.waking += len(seq)
        for ticket, _ in seq:
            self.loop.call_soon(self._wake, ticket)

    async def enter(self, key, digest):
        if asyncio.get_running_loop() is not self.loop:
            raise RuntimeError("cross-loop API submission")
        # Task.cancel() invalidates its future before enter() gets a turn to
        # run finally. Such a future must never fill a slot in the next group.
        for waiting in tuple(self.pending):
            if waiting.cancelled():
                del self.pending[waiting]
        if self.timer and not self.pending:
            self.flush()
        now = self.loop.time()
        if self.pending and (key != self.key or now >= self.deadline
                             or now >= self.expires):
            self.flush()
        if not self.pending:
            self.deadline = now + self.limit
            self.key = key
        ticket = self.loop.create_future()
        self.pending[ticket] = digest
        if self.timer:
            self.timer.cancel()
        self.expires = min(self.deadline, now + self.gap)
        self.timer = self.loop.call_at(self.expires, self.flush)
        if len(self.pending) == self.capacity:
            self.flush()
        try:
            await ticket
        finally:
            if ticket in self.pending:
                del self.pending[ticket]
                if not self.pending:
                    self.flush()


def install(cls):
    old = cls._add_request
    if getattr(old, "_weave_burst", False):
        return

    @wraps(old)
    async def admit(self, request, prompt, parent_req, index, queue):
        async def submit():
            return await old(self, request, prompt, parent_req, index, queue)
        cfg = getattr(getattr(self, "vllm_config", None), "scheduler_config", None)
        cap = getattr(cfg, "max_num_seqs", 0)
        if type(self.engine_core).__name__ != "AsyncMPClient" or not 1 < cap <= 32:
            return await submit()
        key = group(request, parent_req, cfg.max_num_batched_tokens)
        gate = getattr(self, "_weave_admission", None)
        if key is None or self.output_processor.has_request(request.request_id):
            if gate is not None and not request.priority and not request.abort_immediately:
                await gate.follow()
            return await submit()
        if gate is None:
            gate = self._weave_admission = Admission(cap)
        before = gate.full
        await gate.enter(key, content(request.prompt_token_ids))
        if gate.full != before and getattr(self, "_weave_reported", 0) < gate.full:
            self._weave_reported = gate.full
            print(f"q38_weave bounded full admission {gate.full} size={cap}", flush=True)
        try:
            return await submit()
        except asyncio.CancelledError:
            if self.output_processor.has_request(request.request_id):
                await self.abort(request.request_id, internal=True)
            raise

    admit._weave_burst = True
    cls._add_request = admit


def register():
    frame = sys._getframe()
    modules = set()
    while frame is not None:
        modules.add(frame.f_globals.get("__name__"))
        frame = frame.f_back
    if "vllm.v1.worker.worker_base" in modules or "vllm.v1.engine.core" in modules:
        return
    if (multiprocessing.current_process().name == "MainProcess"
            or "vllm.entrypoints.launchers.api_server.entry" in modules):
        from vllm.v1.engine.async_llm import AsyncLLM
        install(AsyncLLM)
