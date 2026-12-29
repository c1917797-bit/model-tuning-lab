"""Verify allocator backpressure without opening a device or inferring it from a peak."""

import heapq
import time

import switch_rewrite_host as host_graph
from switch_trial import require

_BLOCK = {"rank", "requested_bytes", "blocked_ns", "live_bytes", "reason", "sequence"}
_RETRY = {
    "rank",
    "requested_bytes",
    "released_ns",
    "released_bytes",
    "retry_ns",
    "retry_live_bytes",
    "success",
    "after_bytes",
    "release_sequence",
    "retry_sequence",
}
_NUMBERS = (_BLOCK | _RETRY) - {"reason", "success"}
_WAIT = _BLOCK | _RETRY | {"host_id", "consumer_id"}


def _nat(x):
    return type(x) is int and 0 <= x < 2**63


def _snapshot(raw, fields):
    require(type(raw) is dict and raw.keys() == fields, "missing or extra allocation evidence")
    require(all(_nat(raw[k]) for k in fields & _NUMBERS), "invalid allocator counter")
    if "reason" in fields:
        require(raw["reason"] == "capacity", "not a capacity block")
    if "success" in fields:
        require(raw["success"] is True, "allocation retry failed")
    return raw.copy()


def _ledger(w):
    """Only one release, immediately followed by the same successful request."""
    require(
        w["release_sequence"] == w["sequence"] + 1 and w["retry_sequence"] == w["sequence"] + 2,
        "nonconsecutive allocator events",
    )
    require(
        w["blocked_ns"] < w["released_ns"] <= w["retry_ns"],
        "invalid allocation clocks",
    )
    require(
        w["requested_bytes"] > 0
        and w["released_bytes"] > 0
        and w["live_bytes"] - w["released_bytes"] == w["retry_live_bytes"]
        and w["retry_live_bytes"] + w["requested_bytes"] == w["after_bytes"],
        "allocation bytes do not balance",
    )


def verify_wait(wait, host, peak_bytes, capacity_bytes):
    """Check one allocator transaction. The caller still needs a causal device path."""
    w = _snapshot(wait, _WAIT)
    _ledger(w)
    rank = w["rank"]
    require(
        _nat(capacity_bytes)
        and 0 < w["requested_bytes"] <= capacity_bytes
        and type(peak_bytes) is list
        and rank < len(peak_bytes)
        and all(_nat(p) and p <= capacity_bytes for p in peak_bytes)
        and max(w["live_bytes"], w["after_bytes"]) <= peak_bytes[rank],
        "allocation incompatible with rank peak or capacity",
    )
    shortfall = w["live_bytes"] + w["requested_bytes"] - capacity_bytes
    require(shortfall > 0, "no live capacity shortfall")
    require(
        type(host) is dict
        and host.get("kind") in ("sync", "capacity")
        and all(type(w[k]) is str and w[k].strip() for k in ("host_id", "consumer_id"))
        and host.get("id") == w["host_id"] != w["consumer_id"]
        and all(
            k not in host or (_nat(host[k]) and host[k] == w[k])
            for k in ("rank", "requested_bytes")
        ),
        "unbound allocation or consumer",
    )
    start, end = host.get("start_ns"), host.get("end_ns")
    require(
        _nat(start) and _nat(end) and w["blocked_ns"] <= start < end <= w["released_ns"],
        "sync is not entirely inside the allocation block",
    )
    return dict(
        host_id=w["host_id"],
        rank=rank,
        requested_bytes=w["requested_bytes"],
        shortfall_bytes=shortfall,
        wait_ns=end - start,
        sequence=w["sequence"],
        retry_sequence=w["retry_sequence"],
        consumer_id=w["consumer_id"],
    )


def _depends(events, consumer, source):
    pending = [consumer]
    seen = set()
    while pending:
        key = pending.pop()
        if key == source:
            return True
        if key not in seen:
            seen.add(key)
            pending.extend(events[key]["deps"])
    return False


def verify_transactions(waits, consumers):
    """Reconcile individually checked waits using earliest possible consumer starts."""
    require(type(waits) is list and type(consumers) is dict, "missing allocation ledger")
    for w in waits:
        _snapshot(w, _WAIT)
        _ledger(w)
        require(
            type(w["host_id"]) is str
            and type(w["consumer_id"]) is str
            and _nat(consumers.get(w["consumer_id"]))
            and w["retry_ns"] <= consumers[w["consumer_id"]],
            "missing or premature allocation consumer",
        )
    require(len({w["host_id"] for w in waits}) == len(waits), "duplicate allocation sync")
    ordered = sorted(waits, key=lambda w: (w["rank"], w["sequence"]))
    for prev, cur in zip(ordered, ordered[1:]):
        if prev["rank"] != cur["rank"]:
            continue
        gap = cur["sequence"] - prev["retry_sequence"]
        require(gap > 0 and prev["retry_ns"] <= cur["blocked_ns"], "reused allocator interval")
        require(
            gap > 1 or prev["after_bytes"] == cur["live_bytes"],
            "inconsistent consecutive allocator snapshots",
        )
    # A successful allocation must stay live until at least its earliest
    # possible consumer. This is a lower bound, not an inferred free time.
    pending = []
    rank = None
    for w in ordered:
        if rank != w["rank"]:
            rank = w["rank"]
            pending.clear()
            outstanding = 0
        for at, observed in (
            (w["blocked_ns"], w["live_bytes"]),
            (w["released_ns"], w["retry_live_bytes"]),
        ):
            while pending and pending[0][0] <= at:
                outstanding -= heapq.heappop(pending)[1]
            require(outstanding <= observed, "unconsumed allocations exceed live bytes")
        heapq.heappush(pending, (consumers[w["consumer_id"]], w["requested_bytes"]))
        outstanding += w["requested_bytes"]


def verify(group, devices, record, waits, *, peak_bytes, capacity_bytes):
    """Return only covered sync spans. Never mutate or reclassify the source graph."""
    require(type(waits) is list, "allocation waits must be a list")
    if not waits:
        return []
    events = {e["id"]: e for e in host_graph.build(group, devices, record)}
    hosts = {e["id"]: e for e in record["host"]}
    tasks = {e["id"]: e for e in devices}
    require(
        type(peak_bytes) is list and len(peak_bytes) == len(group["execution"]["ranks"]),
        "missing physical rank peaks",
    )
    result = []
    for w in waits:
        require(type(w) is dict and type(w.get("host_id")) is str, "missing allocation sync")
        summary = verify_wait(w, hosts.get(w["host_id"]), peak_bytes, capacity_bytes)
        task = tasks.get(w["consumer_id"])
        require(
            w["blocked_ns"] >= group["start_ns"]
            and task is not None
            and task["rank"] == w["rank"]
            and _depends(events, task["id"], w["host_id"]),
            "missing same-rank allocation consumer or ambiguous clocks",
        )
        result.append(summary)
    verify_transactions(waits, {key: t["start_ns"] - t["error_ns"] for key, t in tasks.items()})
    return result


def capture(recorder, blocked, wait_for_release, release_and_retry, *, deps=()):
    """Measure a blocking callback, then bind the allocator log to exported handles.

    The release is committed after the wait returns. A post-release wakeup
    cannot prove that the entire sync interval was caused by capacity.
    """
    first = _snapshot(blocked, _BLOCK)
    require(first["blocked_ns"] <= time.perf_counter_ns(), "allocation block in the future")
    with recorder.span("sync", deps=deps) as handle:
        wait_for_release()
    ready = time.perf_counter_ns()
    retry = _snapshot(release_and_retry(), _RETRY)
    require(
        retry["rank"] == first["rank"]
        and retry["requested_bytes"] == first["requested_bytes"]
        and ready <= retry["released_ns"] <= retry["retry_ns"] <= time.perf_counter_ns(),
        "retry identity or release clock drift",
    )
    transaction = {**first, **retry}
    _ledger(transaction)

    def bind(consumer):
        source = recorder.exported_id(handle)
        key = recorder.exported_id(consumer)
        require(key.startswith(f"d{first['rank']}_"), "expected a same-rank device handle")
        return dict(transaction, host_id=source, consumer_id=key)

    return handle, bind
