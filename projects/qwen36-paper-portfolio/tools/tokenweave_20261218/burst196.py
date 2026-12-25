"""Experimental bounded burst collection for vLLM 0.30 EngineCoreProc.

Never waits for an idle service's initial input or for a specific batch shape.
No prompt content, request IDs, references or expected answer data are read.
"""
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
from queue import Empty
import time

CORE="268bf40534a853812867ae8e80040f190983cb364b41182b55969aace20c93f5"
BUDGET_NS=8_000_000
GAP_NS=2_000_000


def attach(cls,add,emit=None,clock=time.monotonic_ns):
    original=cls._process_input_queue
    if getattr(original,"_burst196",False):
        return

    @wraps(original)
    def intake(self):
        result=original(self)
        sched=self.scheduler
        running,waiting=sched.get_request_counts()
        limit=sched.max_num_running_reqs
        if not waiting and getattr(self,"_queued_events",None):
            for event in self._queued_events:
                emit(event)
            self._queued_events.clear()
        if not waiting or not running:
            self._burst_pending=False
        if not waiting or not self.is_running():
            return result
        if emit is not None and not hasattr(self,"_queued_events"):
            self._queued_events=[]
        def record(reason,added=0,elapsed=0):
            if emit is not None:
                self._queued_events.append(dict(reason=reason,running=running,waiting=waiting,
                                                limit=limit,added=added,elapsed_ns=elapsed))
        if not running:
            record("initial")
            return result
        if running+waiting>=limit:
            record("full")
            return result
        if waiting<2:
            record("single")
            return result
        # Apply the budget at most once to the same backlog. A blocked waiting
        # queue must not penalize each decode step until a request finishes.
        if getattr(self,"_burst_pending",False):
            return result
        self._burst_pending=True
        started=clock()
        added=0
        while self.is_running() and running+waiting+added<limit:
            left=BUDGET_NS-(clock()-started)
            if left<=0:
                break
            try:
                item=self.input_queue.get(timeout=min(GAP_NS,left)/1e9)
            except Empty:
                break
            self._handle_client_request(*item)
            if item[0]!=add:
                break
            added+=1
        record("collect",added,clock()-started)
        return result

    intake._burst196=True
    cls._process_input_queue=intake


def register():
    if "q196_burst" not in os.getenv("VLLM_PLUGINS","").split(","):
        return
    from vllm.v1.engine import core
    if sha256(Path(core.__file__).read_bytes()).hexdigest()!=CORE:
        raise RuntimeError("unverified engine")
    def emit(row):
        with Path(os.environ["Q196_TRACE"]).open("a") as f:
            print(json.dumps(dict(row,pid=os.getpid()),sort_keys=True),file=f)
    attach(core.EngineCoreProc,core.EngineCoreRequestType.ADD,emit)
