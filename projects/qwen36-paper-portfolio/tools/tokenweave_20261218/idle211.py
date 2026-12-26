"""Isolated input-only arrival policy for one pinned vLLM 0.30 core."""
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


def attach(cls,add,emit,clock=time.monotonic_ns):
    native=cls._process_input_queue
    if getattr(native,"_idle211",False):
        return

    @wraps(native)
    def intake(self):
        # Preserve native handling for non-blocking mode. On an idle service,
        # schedule the first accepted request before draining further arrivals.
        if self.process_input_queue_block and self.is_running() and not self.has_work():
            self._notify_idle_state_callbacks()
            if self.input_queue.empty():
                with self.aborts_queue.mutex:
                    self.aborts_queue.queue.clear()
            item=self.input_queue.get(block=True)
            self._handle_client_request(*item)
            if item[0]==add and self.has_work() and self.is_running():
                self._idle211_next=True
                return
            self._idle211_next=False
            return native(self)
        follow=getattr(self,"_idle211_next",False)
        self._idle211_next=False
        result=native(self)
        if not follow or not self.is_running():
            return result
        running,waiting=self.scheduler.get_request_counts()
        limit=self.scheduler.max_num_running_reqs
        started=clock()
        added=0
        if running and waiting:
            while self.is_running() and running+waiting+added<limit:
                left=BUDGET_NS-(clock()-started)
                if left<=0:
                    break
                try:
                    item=self.input_queue.get(timeout=min(left,GAP_NS)/1e9)
                except Empty:
                    break
                self._handle_client_request(*item)
                if item[0]!=add:
                    break
                added+=1
        emit(dict(reason="collect" if running and waiting and running+waiting<limit else "skip",
                  running=running,waiting=waiting,added=added,elapsed_ns=clock()-started))
        return result

    intake._idle211=True
    cls._process_input_queue=intake


def register():
    if "q211_idle" not in os.getenv("VLLM_PLUGINS","").split(","):
        return
    from vllm.v1.engine import core
    if sha256(Path(core.__file__).read_bytes()).hexdigest()!=CORE:
        raise RuntimeError("unverified engine")
    def emit(row):
        with Path(os.environ["Q211_TRACE"]).open("a") as f:
            print(json.dumps(dict(row,pid=os.getpid()),sort_keys=True),file=f)
    attach(core.EngineCoreProc,core.EngineCoreRequestType.ADD,emit)
