"""Short-prompt FIFO trial. No timestamps, request contents, IDs or prior partitions."""
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path


CORE = "268bf40534a853812867ae8e80040f190983cb364b41182b55969aace20c93f5"
BLOCK = 896
BUDGET = 8064
MAX_SEQS = 32


def cut(sizes):
    """Redistribute an otherwise sub-block tail across two FIFO waves.

    Count two MTP rows per running sequence. Do nothing on insufficient
    lookahead, no overflow, a substantial tail or an expensive second wave.
    """
    if len(sizes) != MAX_SEQS-1 or not all(type(k) is int and 0 < k < BLOCK for k in sizes):
        return None
    total = sum(sizes)
    if total+2 <= BUDGET:
        return None
    prefix = 0
    feasible = []
    for n, length in enumerate(sizes, 1):
        prefix += length
        if prefix+2 > BUDGET:
            if total-prefix+length >= BLOCK:
                return None
            break
        left = prefix+2
        right = total-prefix+2*(n+1)
        if right <= BUDGET:
            feasible.append((max(left, right), n))
    return min(feasible)[1] if feasible else None


def online(sizes):
    """Act before the arrival queue fills. No padding or blocking in the engine.

    Forecast one full burst using mean visible length. When a greedy prefix
    would leave a tail shorter than one block, cap this first mixed step at
    half of its token budget. Never require requests that have not arrived.
    """
    if not 1 <= len(sizes) <= MAX_SEQS-1 or not all(type(k) is int and 0 < k < BLOCK for k in sizes):
        return None
    if len(sizes)==MAX_SEQS-1:
        return cut(sizes)
    total=sum(sizes)
    projected=(total*(MAX_SEQS-1)+len(sizes)-1)//len(sizes)
    if not BUDGET < projected+2 < BUDGET+BLOCK:
        return None
    used=2
    for i, size in enumerate(sizes):
        if used+size>BUDGET//2:
            return i if i else None
        used+=size
    return None


def attach(cls, add, emit):
    native = cls._process_input_queue
    if getattr(native, "_short256", False):
        return

    @wraps(native)
    def intake(self):
        if not self.process_input_queue_block or not self.is_running():
            return native(self)
        follow = getattr(self, "_short_follow", False)
        self._short_follow = False
        inbox = self.input_queue
        if not self.has_work():
            self._notify_idle_state_callbacks()
            if inbox.empty():
                with self.aborts_queue.mutex:
                    self.aborts_queue.queue.clear()
            item = inbox.get(block=True)
            self._handle_client_request(*item)
            if (item[0] == add and self.has_work() and self.is_running()
                    and 0 < item[1][0].num_prompt_tokens < BLOCK):
                self._short_follow = True
                return
            return native(self)
        if not follow or self.scheduler.max_num_running_reqs != MAX_SEQS:
            return native(self)
        running, waiting = self.scheduler.get_request_counts()
        # One consumer. Producers may append, never reorder the selected prefix.
        with inbox.mutex:
            pending = tuple(inbox.queue) if len(inbox.queue) < MAX_SEQS else ()
        sizes = [item[1][0].num_prompt_tokens for item in pending if item[0] == add]
        count = online(sizes) if len(sizes) == len(pending) and running+waiting <= 1 else None
        if count is not None:
            for index in range(count):
                value = inbox.get_nowait()
                if value is not pending[index]:
                    raise RuntimeError("FIFO ownership changed")
                self._handle_client_request(*value)
        emit(dict(running=running, waiting=waiting, ready=len(sizes), rows=sum(sizes), admitted=count, pid=os.getpid()))
        if count is None:
            return native(self)
    intake._short256 = True
    cls._process_input_queue = intake


def register():
    if "q256_fifo" not in os.getenv("VLLM_PLUGINS", "").split(","):
        return
    from vllm.v1.engine import core
    if sha256(Path(core.__file__).read_bytes()).hexdigest() != CORE:
        raise RuntimeError("unverified engine")
    def emit(row):
        with Path(os.environ["Q256_TRACE"]).open("a") as out:
            print(json.dumps(row, sort_keys=True), file=out)
    attach(core.EngineCoreProc, core.EngineCoreRequestType.ADD, emit)
