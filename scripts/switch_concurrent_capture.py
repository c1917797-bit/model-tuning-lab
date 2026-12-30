"""Closed-loop online request capture with no transport, model or service ownership."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import re
import threading
import time

from switch_rewrite_dataset import WIDTHS


_FIELDS = {
    "input_tokens",
    "input_ids_sha256",
    "tokens",
    "answer_sha256",
    "first_ns",
    "last_ns",
    "finish",
    "cached_tokens",
    "stream_sha256",
}
_EMPTY_IDS = sha256(b"[]").hexdigest()
_EMPTY_STREAM = sha256(b"").hexdigest()
_REASONS = {
    "input_drift",
    "output_drift",
    "output_at_limit",
    "unsupported_stream",
    "invalid_stream",
}


class Rejected(ValueError):
    """Only these transport and comparison outcomes may cross the callback boundary."""

    def __init__(self, reason):
        if type(reason) is not str or reason not in _REASONS:
            raise ValueError("unknown rejection category")
        super().__init__(reason)
        self.reason = reason


def _error(reason, request=None, started=0, completed=0):
    error = (
        TimeoutError("online capture expired or cancelled")
        if reason == "timeout"
        else ValueError("online capture failed")
    )
    error.diagnostic = dict(
        reason=reason, request_sha256=request, started=started, completed=completed
    )
    return error


def _pin(value):
    return type(value) is str and value != "0" * 64 and re.fullmatch("[0-9a-f]{64}", value)


def _freeze(prompts):
    requests = []
    for key, text in prompts.copy().items():
        if not (_pin(key) and type(text) is str and text):
            raise _error("capture")
        try:
            pin = sha256(text.encode("utf-8")).hexdigest()
        except UnicodeError:
            pin = None
        if pin is None:
            raise _error("capture")
        requests.append((key, text, pin))
    return requests


def _check(row, limit, start, end, stop_ids=None):
    if not (
        type(row) is dict
        and row.keys() == (_FIELDS if stop_ids is None else _FIELDS | {"stop_id"})
        and (stop_ids is None or type(row["stop_id"]) is int and row["stop_id"] in stop_ids)
        and all(type(row[k]) is int for k in ("input_tokens", "tokens", "first_ns", "last_ns"))
        and 0 < row["input_tokens"] < 2**31
        and 1 <= row["tokens"] <= limit
        and start < row["first_ns"] <= row["last_ns"] <= end
        and (row["tokens"] == 1) == (row["first_ns"] == row["last_ns"])
        and type(row["finish"]) is str
        and row["finish"] == "stop"
        and (
            row["cached_tokens"] is None
            or type(row["cached_tokens"]) is int
            and row["cached_tokens"] == 0
        )
        and all(_pin(row[k]) for k in ("input_ids_sha256", "answer_sha256", "stream_sha256"))
        and row["input_ids_sha256"] != _EMPTY_IDS
        and row["answer_sha256"] != _EMPTY_IDS
        and row["stream_sha256"] != _EMPTY_STREAM
    ):
        raise Rejected("invalid_stream")


def capture(
    prompts, *, send, concurrency, max_tokens, timeout_s, deadline_ns, validate=None, stop_ids=None
):
    """Run one arm. The transport must bound its own I/O and cooperate with the stop event.

    The supervisor cancels at the first overdue request, including a stalled last request,
    and joins all workers before returning control to the service owner.
    """
    if not (
        type(concurrency) is int
        and concurrency in WIDTHS
        and type(prompts) is dict
        and len(prompts) >= concurrency
        and callable(send)
        and (validate is None or callable(validate))
        and type(max_tokens) is int
        and 0 < max_tokens < 2**31
        and type(timeout_s) in (float, int)
        and 0 < timeout_s <= 3600
        and type(deadline_ns) is int
    ):
        raise _error("capture")
    requests = _freeze(prompts)
    timeout_ns = int(timeout_s * 10**9)
    if not timeout_ns or time.perf_counter_ns() >= deadline_ns:
        raise _error("timeout")
    rows = [None] * len(requests)
    gate = threading.Barrier(concurrency)
    stop = threading.Event()
    changed = threading.Condition()
    active = {}
    claimed = 0
    failure = None

    def cancel(reason, index=None):
        # Called under changed. Cancellation and the last accepted completion
        # share a lock, so a late callback cannot change the diagnosis.
        nonlocal failure
        if failure is None:
            key = requests[index][0] if index in active else None
            failure = (reason, key)
        stop.set()
        changed.notify_all()

    def expire():
        due = min(active.values(), default=deadline_ns)
        first = [i for i, t in active.items() if t == due]
        cancel("timeout", first[0] if len(first) == 1 else None)

    def worker():
        nonlocal claimed
        i = None
        try:
            gate.wait()
            first = True
            while True:
                with changed:
                    # A very fast sender cannot claim a second row before every
                    # lane has claimed its first. No completion barrier follows.
                    if not first:
                        changed.wait_for(lambda: claimed >= concurrency or stop.is_set())
                    if stop.is_set() or claimed == len(requests):
                        return
                    i = claimed
                    key, text, pin = requests[i]
                    start = time.perf_counter_ns()
                    if start >= min(active.values(), default=deadline_ns):
                        expire()
                        return
                    due = active[i] = min(start + timeout_ns, deadline_ns)
                    claimed += 1
                    first = False
                    changed.notify_all()
                reply = send(text, max_tokens=max_tokens, deadline_ns=due, stop=stop)
                end = time.perf_counter_ns()
                if end >= due or stop.is_set():
                    raise TimeoutError
                if type(reply) is dict:
                    reply = reply.copy()
                _check(reply, max_tokens, start, end, stop_ids)
                with changed:
                    if stop.is_set():
                        return
                    row = dict(
                        reply, request_sha256=key, prompt_sha256=pin, start_ns=start, end_ns=end
                    )
                    # Check after stopping the client clock but before releasing the slot.
                    if validate is not None:
                        try:
                            validate(row.copy())
                        except Rejected as exc:
                            cancel(exc.reason, i)
                            return
                    rows[i] = row
                    del active[i]
                    changed.notify_all()
        except BaseException as exc:
            # Callback exceptions may contain a prompt, an endpoint or a response body.
            with changed:
                reason = "timeout" if isinstance(exc, TimeoutError) else "capture"
                label = getattr(exc, "reason", None) if type(exc) is Rejected else None
                if type(label) is str and label in _REASONS:
                    reason = label
                cancel(reason, i)

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        try:
            for _ in range(concurrency):
                pool.submit(worker)
            with changed:
                while not stop.is_set() and (claimed < len(rows) or active):
                    remaining = min(active.values(), default=deadline_ns) - time.perf_counter_ns()
                    if remaining <= 0:
                        expire()
                        break
                    changed.wait(min(remaining, timeout_ns) / 10**9)
        except (RuntimeError, OSError):
            with changed:
                cancel("capture")
        finally:
            with changed:
                stop.set()
                changed.notify_all()
            gate.abort()
    completed = sum(row is not None for row in rows)
    if failure or completed < len(rows) or time.perf_counter_ns() >= deadline_ns:
        raise _error(*(failure or ("timeout", None)), started=claimed, completed=completed)
    return rows
