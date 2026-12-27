"""Observe an isolated vLLM 0.30 input queue without changing admission."""
from collections import deque
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
import time

CORE = "268bf40534a853812867ae8e80040f190983cb364b41182b55969aace20c93f5"


class Intake:
    def __init__(self, queue, add, emit, clock=time.monotonic_ns):
        self.emit = emit
        self.clock = clock
        self.pending = []
        self.rows = []
        self.left = 0
        self.step = 0
        self.arrivals = deque()
        with queue.mutex:
            if any(item[0] == add for item in queue.queue):
                raise RuntimeError("missed initial arrivals")
            put, get = queue._put, queue._get

            # Both callbacks already run under the same queue mutex. Do not copy
            # IDs or prompts, add a waiter, change FIFO order or lock recursively.
            def push(item):
                result = put(item)
                if item[0] == add:
                    self.arrivals.append(clock())
                return result

            def pop():
                item = get()
                if item[0] == add:
                    self.pending.append((self.arrivals.popleft(), clock()))
                return item

            queue._put, queue._get = push, pop

    def drained(self, begin):
        end = self.clock()
        self.step += 1
        if self.pending:
            self.left = 6
        if self.left:
            self.rows.append(dict(step=self.step, begin=begin, end=end, arrivals=self.pending))
            self.pending = []
            self.left -= 1
            if not self.left:
                self.flush()

    def flush(self):
        if self.rows:
            self.emit(self.rows)
            self.rows = []


def attach(cls, add, emit):
    loop = cls.run_busy_loop
    intake = cls._process_input_queue
    if getattr(loop, "_observed221", False):
        return

    @wraps(loop)
    def observed(self, *args, **kw):
        observer = Intake(self.input_queue, add, emit)
        self._observer221 = observer
        try:
            return loop(self, *args, **kw)
        finally:
            observer.flush()

    @wraps(intake)
    def drain(self):
        observer = self._observer221
        begin = observer.clock()
        result = intake(self)
        observer.drained(begin)
        return result

    observed._observed221 = True
    cls.run_busy_loop = observed
    cls._process_input_queue = drain


def register():
    if "q221_probe" not in os.getenv("VLLM_PLUGINS","").split(","):
        return
    from vllm.v1.engine import core
    if sha256(Path(core.__file__).read_bytes()).hexdigest() != CORE:
        raise RuntimeError("unverified engine")

    def emit(rows):
        with Path(os.environ["Q221_TRACE"]).open("a") as sink:
            for row in rows:
                print(json.dumps(dict(row,pid=os.getpid()),sort_keys=True),file=sink)
    attach(core.EngineCoreProc, core.EngineCoreRequestType.ADD, emit)
