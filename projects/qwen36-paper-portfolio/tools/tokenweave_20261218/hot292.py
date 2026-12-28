"""S292. Isolated prefix-aware first-step trial, never part of a user wheel.

Use the first complete cache block as a hint only. The scheduler still owns
APC lookup, FIFO admission, chunking and the token budget. No new waits.
"""
from array import array
from collections import OrderedDict
from functools import wraps
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path


def block_width(engine):
    scheduler = engine.scheduler
    for obj in (scheduler, engine):
        config = getattr(obj, "vllm_config", None)
        cache = getattr(obj, "cache_config", None) or getattr(config, "cache_config", None)
        if cache is None:
            continue
        if not getattr(cache, "enable_prefix_caching", False):
            return 0
        n = getattr(scheduler, "block_size", None) or getattr(cache, "block_size", None)
        if type(n) is int and n > 0:
            return n
    return 0


def prefix(req, block):
    """Keep only digests in this process. Never emit a digest or token."""
    n = getattr(req, "num_prompt_tokens", None)
    if not block or type(n) is not int or not block < n <= 2 * block:
        return None
    if (getattr(req, "lora_request", None) is not None or getattr(req, "mm_features", None)
            or getattr(req, "prompt_embeds", None) is not None or getattr(req, "resumable", False)):
        return None
    hashes = getattr(req, "block_hashes", None)
    if hashes and len(hashes) == n // block and isinstance(hashes[0], bytes):
        return "block_hash", sha256(hashes[0]).digest()
    ids = getattr(req, "prompt_token_ids", None)
    if not isinstance(ids, (list, tuple)) or len(ids) != n or getattr(req, "cache_salt", None):
        return None
    return "tokens", sha256(array("I", ids[:block])).digest()


def observe(engine, req):
    block = block_width(engine)
    key = prefix(req, block)
    seen = False
    if key is not None:
        if not hasattr(engine, "_recent292"):
            engine._recent292 = OrderedDict()
        recent = engine._recent292
        seen = key in recent
        recent[key] = None
        recent.move_to_end(key)
        if len(recent) > 256:
            recent.popitem(last=False)
    return dict(block=block, source=key[0] if key else "none", eligible=key is not None, seen=seen)


def policy(cls, add, emit):
    """Install inside the S221 timing boundary, preserving one drain per poll."""
    base = cls._process_input_queue
    if getattr(base, "_hot292", False):
        return
    step = cls._process_engine_step
    handle = cls._handle_client_request
    if getattr(step, "_phase289", False):
        raise RuntimeError("unconditional S289 mode already installed")
    observed = getattr(cls.run_busy_loop, "_observed221", False)
    if observed and (base.__code__.co_name != "drain" or not hasattr(base, "__wrapped__")):
        raise RuntimeError("unexpected S221 intake")
    native = base.__wrapped__ if observed else base

    @wraps(handle)
    def dispatch(self, kind, value):
        result = handle(self, kind, value)
        if kind == add and getattr(self, "_single292", False):
            self._hint292 = observe(self, value[0])
        return result

    def first(self, index):
        # Match the pinned engine's existing idle get. A queued control or
        # abort always wins over a split. The next drain is entirely native.
        inbox = self.input_queue
        self._notify_idle_state_callbacks()
        if inbox.empty():
            with self.aborts_queue.mutex:
                self.aborts_queue.queue.clear()
        item = inbox.get(block=True)
        self._handle_client_request(*item)
        if item[0] != add:
            return native(self)
        row = self._hint292
        with inbox.mutex:
            queued = len(inbox.queue)
            control = any(x[0] != add for x in inbox.queue)
        aborted = control or not self.aborts_queue.empty()
        solo = (row["seen"] and not aborted and self.is_running() and self.has_work()
                and tuple(self.scheduler.get_request_counts()) == (0, 1))
        self._event292 = dict(row, pid=os.getpid(), step=index, solo=solo,
                              aborted=aborted, queued=queued)
        if not solo:
            return native(self)

    @wraps(base)
    def intake(self):
        if (not getattr(self, "_single292", False) or not self.process_input_queue_block
                or not self.is_running() or self.has_work()):
            return base(self)
        if observed:
            observer = self._observer221
            start = observer.clock()
            result = first(self, observer.step + 1)
            observer.drained(start)
            return result
        return first(self, None)

    @wraps(step)
    def advance(self):
        event = getattr(self, "_event292", None)
        if event is None:
            return step(self)
        self._event292 = None
        active = event["solo"] and tuple(self.scheduler.get_request_counts()) == (0, 1)
        self._active289 = active
        try:
            return step(self)
        finally:
            self._active289 = False
            emit(dict(event, active=active))

    intake._hot292 = True
    cls._handle_client_request = dispatch
    cls._process_input_queue = intake
    cls._process_engine_step = advance


def attach(cls, root, add, tail, direct, probe):
    original = cls.process_input_sockets
    if getattr(original, "_receiver292", False):
        return
    if getattr(original, "_tail289", False):
        raise RuntimeError("conflicting receive trial")

    # Borrow the actual S289 receiver without its unconditional phase hook.
    class Receiver:
        process_input_sockets = original
        _process_engine_step = cls._process_engine_step

    tail.attach(Receiver, root, direct, probe)
    receiver = Receiver.process_input_sockets
    out = None

    def emit(row):
        nonlocal out
        if out is None:
            out = (root / "hot.jsonl").open("x", buffering=1)
        print(json.dumps(row, sort_keys=True), file=out)

    @wraps(original)
    def receive(self, input_addresses, coord_input_address, *args, **kwargs):
        if coord_input_address is not None or len(input_addresses) != 1:
            return original(self, input_addresses, coord_input_address, *args, **kwargs)
        self._single292 = True
        try:
            return receiver(self, input_addresses, coord_input_address, *args, **kwargs)
        finally:
            self._single292 = False

    policy(cls, add, emit)
    receive._receiver292 = True
    cls.process_input_sockets = receive


def register():
    names = os.getenv("VLLM_PLUGINS", "").split(",")
    if "q292_hot" not in names:
        return
    if ("q226_probe" not in names or set(names) & {"q287_probe", "q288_direct", "q289_tail"}
            or any(version(p).split("+")[0] != "0.30.0" for p in ("vllm", "vllm-ascend"))):
        raise RuntimeError("requires isolated S226 on 0.30.0")
    import q226_probe
    import q287_probe
    import q288_direct
    import q289_tail
    from vllm.v1.engine import core

    q226_probe.register()
    attach(core.EngineCoreProc, Path(os.environ["Q226_TRACE"]).parent,
           core.EngineCoreRequestType.ADD, q289_tail, q288_direct, q287_probe)
