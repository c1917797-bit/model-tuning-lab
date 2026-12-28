"""Derive the bounded, one-launch FIFO experiment from the sealed rc4 intake."""
from hashlib import sha256


SOURCE = "972e4fddae97596b31680c0883bbe46bad4d4f36f617dcd7bd4c4f226059d823"


HELPERS = b'''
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


'''


def derive(source: bytes) -> bytes:
    if type(source) is not bytes or sha256(source).hexdigest() != SOURCE:
        raise ValueError("unexpected rc4 intake source")

    def change(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError("ambiguous intake boundary")
        source = source.replace(old, new)

    change(b"import os\n", b"import json\nimport os\n")
    change(b"class _Intake:\n", HELPERS + b"class _Intake:\n")
    change(b"        self.block = None\n", b"        self.block = self.wave = None\n")
    change(b"            state.remember(args[1][0])\n", b'''            state.remember(args[1][0])
        if state is not None and state.wave is not None:
            wave = state.wave
            if len(args) != 2 or args[0] != add or not wave.remaining:
                wave.valid = False
            else:
                wave.remaining -= 1
''')
    change(b"    def intake(self):\n", b'''    def intake(self):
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
''')
    marker = b"            if (not self.aborts_queue.empty()\n"
    change(marker, b"            previous = None\n" + marker)
    marker = b"        if (item[0] != add or (not state.seen and pair is None)\n"
    change(marker, b'''        if not state.seen and self.aborts_queue.empty():
            req = item[1][0]
            client = getattr(req, "client_index", None)
            if _wave_size(req, client, state.block):
                state.wave = _Wave(client, previous)
''' + marker)
    marker = b"        state.cold = not state.seen\n"
    change(marker, b"        state.wave = None\n" + marker)
    marker = b"        if state is None or not state.solo:\n"
    change(marker, b'''        if state is not None and state.wave is not None and state.wave.first:
            return state.wave.launch(self, step)
''' + marker)
    return source
