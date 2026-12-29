"""Replay a mixed arrival trace on one monotonic clock with bounded streaming workers."""

from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
import math
import threading
import time

from switch_traffic import distribution
from switch_trial import digest, require
from switch_tuning import metrics, positive


def _request(stream, i, ref, sid, deadline, stop, load, cache, start, arrival, dispatch):
    first = last = end = final = None
    tokens = []
    events = iter(stream(i, ref["id"], sid, deadline, stop))
    try:
        for event in events:
            now = time.perf_counter_ns()
            require(now < deadline and not stop.is_set(), "arm cancelled or expired")
            require(isinstance(event, dict) and final is None, "invalid or late event")
            if set(event) == {"token_id"}:
                token = event["token_id"]
                require(
                    type(token) is int and token >= 0 and len(tokens) < load["output_tokens"],
                    "invalid token or overrun",
                )
                if not tokens:
                    first = now
                last = now
                tokens.append(token)
                continue
            require(
                set(event)
                == {"id", "sample_id", "input_tokens", "finish", "prompt_sha256", "cached_tokens"}
                and type(event["id"]) is type(ref["id"])
                and event["id"] == ref["id"]
                and event["sample_id"] == sid
                and event["finish"] in ("stop", "length")
                and event["prompt_sha256"] == ref["prompt_sha256"]
                and type(event["input_tokens"]) is int
                and event["input_tokens"] == load["input_tokens"]
                and type(event["cached_tokens"]) is int
                and 0 <= event["cached_tokens"] <= event["input_tokens"]
                and (cache or event["cached_tokens"] == 0),
                "wrong stream, cache count or completion",
            )
            final, end = dict(event), now
    except BaseException:
        stop.set()
        raise
    finally:
        if hasattr(events, "close"):
            events.close()
    require(
        final is not None
        and len(tokens) >= 2
        and first < last <= end
        and time.perf_counter_ns() < deadline
        and not stop.is_set(),
        "incomplete stream",
    )
    answer = digest(tokens)
    require(answer == ref["answer_sha256"], "answer mismatch")
    return dict(
        id=ref["id"],
        prompt_sha256=final["prompt_sha256"],
        input_tokens=final["input_tokens"],
        tokens=len(tokens),
        finish=final["finish"],
        answer_sha256=answer,
        cached_tokens=final["cached_tokens"],
        arrival_ms=arrival,
        dispatch_ms=dispatch,
        first_ms=(first - start) / 1e6 - arrival,
        last_ms=(last - start) / 1e6 - arrival,
        end_ms=(end - start) / 1e6 - arrival,
    )


def capture(case, cfg, sid, references, stream, timeout_s):
    """Return requests indexed by workload and original arrival index.

    A callback must bound its own I/O by the absolute perf_counter_ns deadline
    and observe the shared cancellation event. Never release the arm before join.
    """
    mix = distribution(case)
    require(positive(timeout_s) and timeout_s <= 3600, "invalid arm timeout")
    total = sum(row["concurrency"] for row in mix)
    width = min(cfg["concurrency"], total)
    require(type(width) is int and 1 <= width <= 128, "invalid arrival worker count")
    require(
        len(references) == len(mix)
        and all(len(refs) == row["concurrency"] for refs, row in zip(references, mix)),
        "missing arrival reference",
    )
    jobs = iter(
        sorted(
            (arrival, i, j)
            for i, row in enumerate(mix)
            for j, arrival in enumerate(row["arrivals_ms"])
        )
    )
    rows = [[None] * row["concurrency"] for row in mix]
    cache = cfg["prefix_cache"] != 0
    stop = threading.Event()
    ready = threading.Event()
    lock = threading.Lock()

    def worker():
        ready.wait()
        try:
            while not stop.is_set():
                # One ordered dequeue point for the entire arm, including ties.
                # A worker remains occupied until its stream has terminated.
                with lock:
                    job = next(jobs, None)
                    if job is None:
                        return
                    arrival, i, j = job
                    while not stop.is_set():
                        now = time.perf_counter_ns()
                        require(now < deadline, "arrival deadline exceeded")
                        dispatch = (now - start) / 1e6
                        if dispatch >= arrival:
                            break
                        stop.wait(min((arrival - dispatch) / 1000, (deadline - now) / 1e9))
                if stop.is_set():
                    return
                rows[i][j] = _request(
                    stream,
                    i,
                    references[i][j],
                    sid,
                    deadline,
                    stop,
                    case["workloads"][i],
                    cache,
                    start,
                    arrival,
                    dispatch,
                )
        except BaseException:
            stop.set()
            raise

    # Submit one long-lived task per worker, never one thread per scheduled arrival.
    with ThreadPoolExecutor(max_workers=width) as pool:
        try:
            workers = [pool.submit(worker) for _ in range(width)]
            start = time.perf_counter_ns()
            deadline = start + int(timeout_s * 1e9)
            ready.set()
            done, pending = wait(
                workers,
                timeout=max(0, (deadline - time.perf_counter_ns()) / 1e9),
                return_when=FIRST_EXCEPTION,
            )
            require(
                not pending
                and not stop.is_set()
                and all(task.exception() is None for task in done)
                and all(row is not None for group in rows for row in group),
                "incomplete or invalid arrival arm",
            )
            return rows
        finally:
            stop.set()
            ready.set()


def measure(case, cfg, requests, references, *, warmup, tolerance):
    """Check a complete arm against the frozen trace, then recompute per-class and wall rates."""
    mix = distribution(case)
    require(
        isinstance(requests, list) and len(requests) == len(mix) == len(references),
        "missing arrival class",
    )
    jobs, activity, cells = [], [], {}
    require(
        min(cfg["concurrency"], sum(r["concurrency"] for r in mix)) <= 128,
        "invalid arrival worker count",
    )
    for i, (w, group, refs, plan) in enumerate(zip(case["workloads"], requests, references, mix)):
        n = plan["concurrency"]
        values, signature = metrics(dict(requests=group), dict(w, batch=n), refs)
        cached = 0
        ends, delays = [], []
        for j, (row, at) in enumerate(zip(group, plan["arrivals_ms"])):
            start = row.get("dispatch_ms")
            hits = row.get("cached_tokens")
            end = at + row["end_ms"]
            require(
                type(row.get("arrival_ms")) in (int, float)
                and row["arrival_ms"] == at
                and type(start) in (int, float)
                and at <= start <= at + row["first_ms"]
                and math.isfinite(end)
                and start < end < 3600000,
                "arrival or dispatch drift",
            )
            require(
                type(hits) is int
                and 0 <= hits <= w["input_tokens"]
                and (cfg["prefix_cache"] or not hits),
                "missing or inconsistent cache evidence",
            )
            cached += hits
            jobs.append((at, i, j, start))
            ends.append(end)
            delays.append(start - at)
            activity.extend(((start, 1), (end, -1)))
        total = n * w["input_tokens"]
        rate = cached / total
        target = plan["cache_hit_rate"] if cfg["prefix_cache"] else 0
        if not warmup:
            require(
                abs(cached - target * total) <= tolerance * total + 0.5,
                "measured cache rate outside frozen range",
            )
        values.update(
            throughput_tps=1000
            * sum(r["tokens"] for r in group)
            / (max(ends) - plan["arrivals_ms"][0]),
            tokens=sum(r["tokens"] for r in group),
            start_ms=plan["arrivals_ms"][0],
            end_ms=max(ends),
            cached_tokens=cached,
            cache_hit_rate=rate,
            queue_p95_ms=sorted(delays)[math.ceil(0.95 * n) - 1],
        )
        cells[i] = (values, signature)
    ordered = sorted(jobs)
    require(all(a[3] <= b[3] for a, b in zip(ordered, ordered[1:])), "changed FIFO dispatch order")
    active = 0
    for _, change in sorted(activity):
        active += change
        require(0 <= active <= cfg["concurrency"], "arrival concurrency exceeded")
    wall = max(t for t, _ in activity) - ordered[0][0]
    tokens = sum(row["tokens"] for group in requests for row in group)
    require(positive(wall) and positive(1000 * tokens / wall), "invalid arrival window")
    return cells, dict(tokens=tokens, wall_ms=wall, throughput_tps=1000 * tokens / wall)
