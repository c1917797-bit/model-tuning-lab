"""First-step admission for short requests with a recently observed prefix.

The hint is local to one engine. Only vLLM decides whether a block can be
reused. The native scheduler owns all token budgets and subsequent drains.
"""
from array import array
from collections import OrderedDict
from functools import wraps
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
from types import FunctionType


_CORE = "268bf40534a853812867ae8e80040f190983cb364b41182b55969aace20c93f5"


def _block(engine):
    scheduler = getattr(engine, "scheduler", None)
    config = getattr(engine, "vllm_config", None) or getattr(scheduler, "vllm_config", None)
    if config is None or scheduler is None:
        return None
    parallel = getattr(config, "parallel_config", None)
    spec = getattr(config, "speculative_config", None)
    cache = getattr(scheduler, "cache_config", None) or getattr(config, "cache_config", None)
    if (getattr(parallel, "data_parallel_size", None) != 1
            or getattr(parallel, "pipeline_parallel_size", None) != 1
            or getattr(parallel, "tensor_parallel_size", None) != 4
            or not getattr(cache, "enable_prefix_caching", False)
            or getattr(spec, "num_speculative_tokens", None) != 1
            or getattr(spec, "method", None) not in ("mtp", "qwen3_5_mtp")):
        return 0
    size = getattr(scheduler, "block_size", None) or getattr(cache, "block_size", None)
    return size if type(size) is int and size > 0 else 0


def _prefix(req, block):
    n = getattr(req, "num_prompt_tokens", None)
    if (type(n) is not int or not block < n <= 2 * block
            or getattr(req, "lora_request", None) is not None
            or getattr(req, "mm_features", None) or getattr(req, "resumable", False)
            or getattr(req, "prompt_embeds", None) is not None):
        return None
    hashes = getattr(req, "block_hashes", None)
    if hashes and len(hashes) == n // block and isinstance(hashes[0], bytes):
        return "block", sha256(hashes[0]).digest()
    ids = getattr(req, "prompt_token_ids", None)
    if not isinstance(ids, (list, tuple)) or len(ids) != n or getattr(req, "cache_salt", None):
        return None
    return "tokens", sha256(array("I", ids[:block])).digest()


def _short_key(req, block):
    """Only unsalted text with a complete quarter block and a nonempty tail."""
    n = getattr(req, "num_prompt_tokens", None)
    if (type(block) is not int or block < 4 or block % 4 or type(n) is not int
            or not block // 4 < n < block or getattr(req, "resumable", False)
            or getattr(req, "cache_salt", None) is not None
            or getattr(req, "lora_request", None) is not None
            or getattr(req, "prompt_embeds", None) is not None
            or getattr(req, "encoder_prompt_token_ids", None) is not None):
        return None
    for field in ("mm_features", "multi_modal_data", "multi_modal_inputs", "mm_hashes"):
        value = getattr(req, field, None)
        if value is not None and (not isinstance(value, (tuple, list, dict)) or len(value)):
            return None
    ids = getattr(req, "prompt_token_ids", None)
    if not isinstance(ids, (list, tuple)) or len(ids) != n:
        return None
    edge = block // 4
    return sha256(array("I", ids[:edge])).digest(), sha256(array("I", ids[edge:])).digest()


def _cold_neighbor(inbox, add, item, pair, block):
    """Look only at the ready FIFO head. Never consume a second message."""
    if pair is None:
        return False
    try:
        client = item[1][0].client_index
        if type(client) is not int or client < 0:
            return False
        with inbox.mutex:
            if not inbox.queue or inbox.queue[0][0] != add:
                return False
            head = inbox.queue[0]
        # Only the consumer removes messages. Producers may append controls
        # during this comparison, so recheck the complete queue before use.
        other = head[1][0]
        peer = other.client_index
        if type(peer) is not int or peer != client:
            return False
        key = _short_key(other, block)
        if key is None or pair[0] != key[0] or pair[1] == key[1]:
            return False
        with inbox.mutex:
            return bool(inbox.queue and inbox.queue[0] is head
                        and all(message[0] == add for message in inbox.queue))
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError):
        return False


class _SharedPrefixes:
    """Keep 256 distinct short prefixes, separate from the full-block LRU."""
    def __init__(self):
        self.recent = OrderedDict()

    def observe(self, req, block):
        self.last_pair = None
        try:
            pair = _short_key(req, block)
        except (TypeError, ValueError, OverflowError, IndexError):
            return False
        if pair is None:
            return False
        self.last_pair = pair
        prefix, tail = pair
        # A first digest remembers a single distinct tail. None means at
        # least two tails were already seen. Test before including this ADD.
        first = self.recent.pop(prefix, tail)
        self.recent[prefix] = first if first == tail else None
        if len(self.recent) > 256:
            self.recent.popitem(last=False)
        return first is None



def _wave_size(req, client, block):
    n = getattr(req, "num_prompt_tokens", None)
    peer = getattr(req, "client_index", None)
    ids = getattr(req, "prompt_token_ids", None)
    if (type(peer) is not int or peer < 0 or peer != client
            or type(n) is not int or not 0 < n < block
            or not isinstance(ids, (list, tuple)) or len(ids) != n
            or getattr(req, "resumable", False) or getattr(req, "priority", 0) != 0
            or getattr(req, "cache_salt", None) is not None
            or getattr(req, "lora_request", None) is not None
            or getattr(req, "prompt_embeds", None) is not None
            or getattr(req, "encoder_prompt_token_ids", None) is not None):
        return 0
    for field in ("mm_features", "multi_modal_data", "multi_modal_inputs", "mm_hashes"):
        value = getattr(req, field, None)
        if value is not None and (not isinstance(value, (tuple, list, dict)) or len(value)):
            return 0
    return n


class _Wave:
    """Observe one natural launch. Keep only counts and client ownership."""
    def __init__(self, client, previous):
        self.client = client
        self.previous = previous == client
        self.snapshot = self.ready = None
        self.first = self.valid = True
        self.pressure = self.adopted = False
        self.remaining = 0

    def finish(self):
        valid = self.valid and self.remaining == 0
        print("q38_weave wave " + json.dumps(dict(
            pid=os.getpid(), previous=self.previous, snapshot=self.snapshot,
            ready=self.ready, pressure=self.pressure, adopted=self.adopted,
            valid=valid), separators=(",", ":")), flush=True)
        return self.client if valid and self.pressure else None

    def launch(self, engine, step):
        self.first = False
        executor = getattr(engine, "model_executor", None)
        attrs = getattr(executor, "__dict__", None)
        execute = getattr(executor, "execute_model", None)
        if (not self.valid or not callable(execute) or not isinstance(attrs, dict)
                or not engine.aborts_queue.empty()
                or tuple(engine.scheduler.get_request_counts()) != (0, 1)):
            self.valid = False
            return step(engine)
        present = "execute_model" in attrs
        old = attrs.get("execute_model")

        def capture(*args, **kwargs):
            output = execute(*args, **kwargs)
            if self.snapshot is not None or kwargs.get("non_block") is not True:
                self.valid = False
            else:
                self.snapshot = engine.input_queue.qsize()
            return output

        attrs["execute_model"] = capture
        try:
            result = step(engine)
            if self.snapshot is None:
                self.valid = False
            return result
        finally:
            if attrs.get("execute_model") is not capture:
                self.valid = False
            elif present:
                attrs["execute_model"] = old
            else:
                del attrs["execute_model"]

    def follow(self, engine, add, block):
        """One consumer. Snapshot under lock, inspect lengths outside it."""
        queue = engine.input_queue
        scheduler = engine.scheduler
        limit = getattr(scheduler, "max_num_running_reqs", None)
        with queue.mutex:
            self.ready = len(queue.queue)
            pending = tuple(queue.queue) if type(limit) is int and self.ready < limit else ()
        config = getattr(getattr(engine, "vllm_config", None), "scheduler_config", None)
        budget = getattr(scheduler, "max_num_scheduled_tokens", None)
        if budget is None:
            budget = getattr(config, "max_num_batched_tokens", None)
        if (not self.valid or not engine.process_input_queue_block
                or not engine.is_running() or not engine.aborts_queue.empty()
                or tuple(scheduler.get_request_counts()) != (1, 0)
                or type(budget) is not int or budget <= 0
                or not pending
                or self.snapshot is None or self.snapshot > self.ready):
            self.valid = False
            return False
        try:
            sizes = [_wave_size(payload[0], self.client, block) if kind == add else 0
                     for kind, payload in pending]
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            self.valid = False
            return False
        if not all(sizes):
            self.valid = False
            return False
        self.remaining = self.ready
        # MTP1 reserves the target and one draft per active request.
        used = 2
        for i, size in enumerate(sizes):
            if used + size > budget:
                self.pressure = i > 0 and sum(sizes[i:]) < block
                break
            used += size
        n = self.snapshot
        if (not self.previous or not self.pressure or not 0 < n < self.ready
                or sum(sizes[:n]) + 2 > budget or sum(sizes[n:]) < block
                or sum(sizes[n:]) + 2 * (n + 1) > budget):
            return False
        with queue.mutex:
            if len(queue.queue) != self.ready or queue.queue[0] is not pending[0]:
                self.valid = False
                return False
        for _ in range(n):
            if (not engine.is_running() or not engine.aborts_queue.empty()
                    or queue.qsize() != self.remaining):
                self.valid = False
                return False
            engine._handle_client_request(*queue.get_nowait())
        if not engine.aborts_queue.empty() or queue.qsize() != self.remaining:
            self.valid = False
            return False
        self.adopted = True
        return True


class _Intake:
    def __init__(self):
        self.recent = OrderedDict()
        self.short = _SharedPrefixes()
        self.cold = self.cold_activated = self.cold_announced = False
        self.short_seen = self.short_activated = self.short_announced = False
        self.block = self.wave = None
        self.seen = self.solo = self.active = False
        self.activated = self.announced = False

    def enabled(self, engine):
        if self.block is None:
            self.block = _block(engine)
        return bool(self.block)

    def remember(self, req):
        self.short_seen = self.short.observe(req, self.block)
        if self.short_seen:
            self.seen = True
            return
        self.seen = False
        try:
            key = _prefix(req, self.block)
        except (TypeError, ValueError, OverflowError, IndexError):
            return
        if key is not None:
            self.seen = key in self.recent
            self.recent[key] = None
            self.recent.move_to_end(key)
            if len(self.recent) > 256:
                self.recent.popitem(last=False)


class _Pending:
    """Deliver the already consumed multipart message exactly once."""
    def __init__(self, frames):
        self.frames = frames

    def recv_multipart(self, *, copy):
        frames, self.frames = self.frames, None
        return frames


class _Proxy:
    def __init__(self, original):
        self.original = original

    def __getattr__(self, name):
        return getattr(self.original, name)


def _private_zmq(zmq, engine, state):
    class Poller(_Proxy):
        registered = False
        sock = None

        def register(self, sock, flags):
            result = self.original.register(sock, flags)
            try:
                valid = (not self.registered and flags == zmq.POLLIN
                         and sock.getsockopt(zmq.TYPE) == zmq.DEALER
                         and sock.getsockopt(zmq.RCVTIMEO) == -1)
            except (AttributeError, OSError, zmq.ZMQError):
                valid = False
            self.registered = True
            self.sock = sock if valid else None
            engine._weave_intake = state if valid else None
            return result

        def poll(self, *args, **kwargs):
            if self.sock is not None and state.active and not args and not kwargs:
                try:
                    frames = self.sock.recv_multipart(copy=False, flags=zmq.DONTWAIT)
                except zmq.Again:
                    pass
                else:
                    return [(_Pending(frames), zmq.POLLIN)]
            return self.original.poll(*args, **kwargs)

    class Module(_Proxy):
        def Poller(self, *args, **kwargs):
            return Poller(zmq.Poller(*args, **kwargs))

    return Module(zmq)


def _install(cls, add):
    receiver = cls.process_input_sockets
    if getattr(receiver, "_weave_receiver", False):
        return
    drain = cls._process_input_queue
    handle = cls._handle_client_request
    step = cls._process_engine_step

    @wraps(receiver)
    def receive(self, input_addresses, coord_input_address, *args, **kwargs):
        if type(self) is not cls or coord_input_address is not None or len(input_addresses) != 1:
            return receiver(self, input_addresses, coord_input_address, *args, **kwargs)
        # Scope the poller to this receiver only. No global zmq or socket changes.
        state = _Intake()
        namespace = receiver.__globals__.copy()
        namespace["zmq"] = _private_zmq(namespace["zmq"], self, state)
        run = FunctionType(receiver.__code__, namespace, receiver.__name__,
                           receiver.__defaults__, receiver.__closure__)
        run.__kwdefaults__ = receiver.__kwdefaults__
        try:
            return run(self, input_addresses, coord_input_address, *args, **kwargs)
        finally:
            self._weave_intake = None

    @wraps(handle)
    def dispatch(self, *args, **kwargs):
        result = handle(self, *args, **kwargs)
        state = getattr(self, "_weave_intake", None)
        if state is not None and len(args) == 2 and args[0] == add and state.enabled(self):
            state.remember(args[1][0])
        if state is not None and state.wave is not None:
            wave = state.wave
            if len(args) != 2 or args[0] != add or not wave.remaining:
                wave.valid = False
            else:
                wave.remaining -= 1
        return result

    @wraps(drain)
    def intake(self):
        state = getattr(self, "_weave_intake", None)
        previous = None
        if state is not None and state.wave is not None:
            wave = state.wave
            if not self.has_work():
                state.wave = None
                previous = wave.finish()
            elif not wave.first and wave.ready is None:
                if wave.follow(self, add, state.block):
                    return
                return drain(self)
        if (type(self) is not cls or not self.process_input_queue_block
                or not self.is_running() or self.has_work()):
            return drain(self)
        state = getattr(self, "_weave_intake", None)
        if state is not None and not state.enabled(self):
            return drain(self)
        inbox = self.input_queue
        if state is not None:
            if state.activated and not state.announced and inbox.empty():
                state.announced = True
                print(f"q38_weave intake active pid={os.getpid()}", flush=True)
            if state.short_activated and not state.short_announced and inbox.empty():
                state.short_announced = True
                print(f"q38_weave subblock active pid={os.getpid()}", flush=True)
            if state.cold_activated and not state.cold_announced and inbox.empty():
                state.cold_announced = True
                print(f"q38_weave cold active pid={os.getpid()}", flush=True)
        # Mirror the stock idle loop. A control may leave the engine idle.
        # A first ADD always ends this loop, even if it is the only message.
        while self.process_input_queue_block and self.is_running() and not self.has_work():
            self._notify_idle_state_callbacks()
            if inbox.empty():
                with self.aborts_queue.mutex:
                    self.aborts_queue.queue.clear()
            item = inbox.get(block=True)
            # The receiver may register while the original idle get blocks.
            state = getattr(self, "_weave_intake", None)
            if state is not None:
                state.seen = state.solo = state.cold = False
                state.short.last_pair = None
            self._handle_client_request(*item)
            if item[0] == add:
                if (state is None or state is not getattr(self, "_weave_intake", None)
                        or not state.enabled(self)):
                    return drain(self)
                break
            previous = None
            if (not self.aborts_queue.empty()
                    or str(getattr(item[0], "name", item[0])).upper() == "ABORT"):
                return drain(self)
        else:
            return drain(self)
        pair, state.short.last_pair = state.short.last_pair, None
        if not state.seen and self.aborts_queue.empty():
            req = item[1][0]
            client = getattr(req, "client_index", None)
            if _wave_size(req, client, state.block):
                state.wave = _Wave(client, previous)
        if (item[0] != add or (not state.seen and pair is None)
                or not self.is_running() or not self.has_work()
                or tuple(self.scheduler.get_request_counts()) != (0, 1)):
            return drain(self)
        if state.seen:
            with inbox.mutex:
                control = any(message[0] != add for message in inbox.queue)
            if control:
                return drain(self)
        elif not _cold_neighbor(inbox, add, item, pair, state.block):
            return drain(self)
        if not self.aborts_queue.empty():
            return drain(self)
        state.wave = None
        state.cold = not state.seen
        state.solo = True

    @wraps(step)
    def advance(self):
        state = getattr(self, "_weave_intake", None)
        if state is not None and state.wave is not None and state.wave.first:
            return state.wave.launch(self, step)
        if state is None or not state.solo:
            return step(self)
        state.solo = False
        state.active = tuple(self.scheduler.get_request_counts()) == (0, 1)
        try:
            result = step(self)
            if state.active:
                if state.cold:
                    state.cold_activated = True
                elif state.short_seen:
                    state.short_activated = True
                else:
                    state.activated = True
            return result
        finally:
            state.active = False

    receive._weave_receiver = True
    cls._handle_client_request = dispatch
    cls._process_input_queue = intake
    cls._process_engine_step = advance
    cls.process_input_sockets = receive


def register():
    """Called by q38_weave.register after its allowlist check."""
    try:
        if any(version(name).split("+")[0] != "0.30.0" for name in ("vllm", "vllm-ascend")):
            return
        from vllm.v1.engine import core
        cls = core.EngineCoreProc
        if (getattr(cls.process_input_sockets, "_weave_receiver", False)
                or sha256(Path(core.__file__).read_bytes()).hexdigest() != _CORE):
            return
        methods = (cls.process_input_sockets, cls._process_input_queue,
                   cls._handle_client_request, cls._process_engine_step)
        if "zmq" not in vars(core) or any(fn.__globals__ is not vars(core) for fn in methods):
            return
        add = core.EngineCoreRequestType.ADD
    except (ImportError, OSError, AttributeError, TypeError):
        return
    _install(cls, add)
