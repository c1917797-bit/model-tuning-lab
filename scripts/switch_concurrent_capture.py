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


def _pin(value):
    return type(value) is str and value != "0" * 64 and re.fullmatch("[0-9a-f]{64}", value)


def _freeze(prompts):
    requests = []
    for key, text in prompts.copy().items():
        if not (_pin(key) and type(text) is str and text):
            raise ValueError("invalid online request identity or prompt")
        try:
            pin = sha256(text.encode("utf-8")).hexdigest()
        except UnicodeError:
            pin = None
        if pin is None:
            raise ValueError("invalid UTF-8 prompt")
        requests.append((key, text, pin))
    return requests


def _check(row, limit, start, end):
    if not (
        type(row) is dict
        and row.keys() == _FIELDS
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
        raise ValueError("invalid online completion")


def capture(prompts, *, send, concurrency, max_tokens, timeout_s, deadline_ns):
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
        and type(max_tokens) is int
        and 0 < max_tokens < 2**31
        and type(timeout_s) in (float, int)
        and 0 < timeout_s <= 3600
        and type(deadline_ns) is int
    ):
        raise ValueError("invalid online capture settings")
    requests = _freeze(prompts)
    timeout_ns = int(timeout_s * 10**9)
    if not timeout_ns or time.perf_counter_ns() >= deadline_ns:
        raise TimeoutError("expired online capture")
    rows = [None] * len(requests)
    gate = threading.Barrier(concurrency)
    stop = threading.Event()
    changed = threading.Condition()
    active = {}
    claimed = 0
    failure = None

    def worker():
        nonlocal claimed, failure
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
                        raise TimeoutError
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
                _check(reply, max_tokens, start, end)
                with changed:
                    rows[i] = dict(
                        reply, request_sha256=key, prompt_sha256=pin, start_ns=start, end_ns=end
                    )
                    del active[i]
                    changed.notify_all()
        except BaseException as exc:
            # Callback exceptions may contain a prompt, an endpoint or a response body.
            with changed:
                if failure is None:
                    failure = TimeoutError if isinstance(exc, TimeoutError) else ValueError
                stop.set()
                changed.notify_all()

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        try:
            for _ in range(concurrency):
                pool.submit(worker)
            with changed:
                while not stop.is_set() and (claimed < len(rows) or active):
                    remaining = min(active.values(), default=deadline_ns) - time.perf_counter_ns()
                    if remaining <= 0:
                        failure = TimeoutError
                        break
                    changed.wait(min(remaining, timeout_ns) / 10**9)
        finally:
            with changed:
                stop.set()
                changed.notify_all()
            gate.abort()
    if failure is TimeoutError or time.perf_counter_ns() >= deadline_ns:
        raise TimeoutError("online capture expired or cancelled")
    if failure or any(row is None for row in rows):
        raise ValueError("online capture failed")
    return rows
