"""Observe the V1 in-process PP FIFO without changing scheduling or output delivery."""

from collections import deque
from hashlib import sha256
import inspect
from pathlib import Path
from types import SimpleNamespace

from switch_ascend_probe_worker import _scheduler
from switch_trial import digest, require

# v1/engine/core.py from the reviewed 0.30.0 distribution.
CORE = "268bf40534a853812867ae8e80040f190983cb364b41182b55969aace20c93f5"


def validate(engine, depth):
    core = engine.engine_core.engine_core
    require(
        depth > 1
        and sha256(Path(inspect.getfile(type(core))).read_bytes()).hexdigest() == CORE
        and core.batch_queue_size == depth == core.batch_queue.maxlen
        and core.step_fn == core.step_with_batch_queue
        and not core.batch_queue,
        "unreviewed or busy pipeline engine",
    )


def step(engine):
    """The core may append at the left, pop at the right, or do both in one call."""
    core = engine.engine_core.engine_core
    queue = core.batch_queue
    before = tuple(queue)
    require(
        1 < core.batch_queue_size == queue.maxlen and len(before) < queue.maxlen,
        "unexpected pipeline depth",
    )
    # Freeze scheduler inputs before update_from_output can change them.
    last = _scheduler(before[-1][1]) if before else None
    items = engine.step()
    after = tuple(queue)
    popped = bool(before) and (not after or after[-1] is not before[-1])
    kept = before[:-1] if popped else before
    added = len(after) - len(kept)
    require(
        core.batch_queue is queue
        and added in (0, 1)
        and len(after) < queue.maxlen
        and all(a is b for a, b in zip(kept, after[added:]))
        and (not added or all(after[0] is not x for x in before))
        and (not items or popped),
        "unmatched pipeline queue transition",
    )
    new = _scheduler(after[0][1]) if added else None
    # Empty scheduler batches produce no worker rows and cannot explain tokens.
    require(not items or last["counts"], "pipeline delivered tokens without work")
    return items, dict(
        issue=new if new and new["counts"] else None,
        drain=last if popped and last["counts"] else None,
    )


def join(batch, events, raw, routes, depth):
    """Use actual submission and completion bounds, retaining original worker clocks."""
    replica = raw["replica"]
    require(len(batch.calls) == len(events), "missing pipeline observation")
    pending, calls = deque(), []
    for (begin, end, outputs), by_replica in zip(batch.calls, events):
        delivered = {k: v for k, v in outputs.items() if routes[k] == replica}
        if replica not in by_replica:
            require(not delivered and not pending, "idle replica has pending pipeline work")
            continue
        event = by_replica[replica]
        sent, done = event["issue"], event["drain"]
        if done is not None:
            require(pending and digest(pending[0][1]) == digest(done), "foreign pipeline drain")
            start, work = pending.popleft()
            require(len(calls) < len(raw["rows"]), "missing pipeline worker row")
            row = raw["rows"][len(calls)]
            require(
                digest({k: row[k] for k in ("new", "counts", "drafts")}) == digest(work)
                and start <= row["start_ns"] < row["end_ns"] <= end,
                "pipeline scheduler, worker or clock drift",
            )
            calls.append((start, end, delivered))
        else:
            require(not delivered, "output before pipeline completion")
        if sent is not None:
            pending.append((begin, sent))
        require(len(pending) < depth, "excess pipeline backlog")
    require(not pending and len(calls) == len(raw["rows"]), "incomplete pipeline evidence")
    return SimpleNamespace(calls=calls, admitted=batch.admitted, internal=batch.internal)
