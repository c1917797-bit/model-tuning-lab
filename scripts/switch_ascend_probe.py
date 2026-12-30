"""Opt-in local vLLM collective RPC bridge for switch_rank_runtime. No device imports."""

from contextlib import contextmanager
from copy import deepcopy
import re
import time
import uuid

from switch_ascend_probe_worker import (
    identity as identity,
    clock_domain,
    code_pin,
    expected_settings as expected_settings,
    dispatch,
    inspect_rank,
)
from switch_rank_runtime import SynchronousSteps
from switch_trial import digest, require
from switch_tuning import bound_sha


def rpc(engine, method, *args, timeout_s=30):
    require(
        callable(method) and type(timeout_s) in (float, int) and 0 < timeout_s <= 600,
        "need a trusted RPC method and a bounded deadline",
    )
    replies = engine.collective_rpc(method, args=tuple(args), timeout=timeout_s)
    require(type(replies) in (list, tuple) and replies, "no worker RPC replies")
    return list(replies)


def _ordered(rows, n):
    require(
        len(rows) == n
        and all(type(r["rank"]) is int for r in rows)
        and sorted(r["rank"] for r in rows) == list(range(n)),
        "missing rank",
    )
    return sorted(rows, key=lambda r: r["rank"])


class _Engine(SynchronousSteps):
    """Track actual submit order and synchronous output commits, never derive worker times."""

    def __init__(self, base, sample):
        self.base = base
        self.sample = sample
        self._on_step = None
        self.clear()

    def clear(self):
        require(self._on_step is None, "cannot clear an active step audit")
        self.calls = []
        self.pending = {}
        self.admitted = {}
        self.internal = {}

    @contextmanager
    def watch_steps(self, review):
        require(
            self._on_step is None and not self.calls and not self.admitted and not self.pending,
            "active or unconsumed step audit",
        )
        base, calls = self.base, self.calls
        count = 0

        def observe():
            nonlocal count
            require(
                self.base is base and self.calls is calls and len(calls) == count + 1,
                "changed engine or skipped step audit",
            )
            review()
            count += 1

        def checked():
            return (
                self._on_step is observe
                and self.base is base
                and self.calls is calls
                and count == len(calls) > 0
            )

        self._on_step = observe
        try:
            yield checked
        finally:
            self._on_step = None

    def add_request(self, rid, prompt, *args, **kwargs):
        parts = rid.split(":")
        require(
            not self.calls
            and rid not in self.admitted
            and len(parts) == 3
            and parts[0] == self.sample
            and bound_sha(parts[2])
            and re.fullmatch("[0-9a-f]{32}", parts[1])
            and len(self.admitted) < 16,
            "foreign, split or duplicate benchmark slot",
        )
        self.admitted[rid] = (len(self.admitted), parts[2], digest(prompt["prompt_token_ids"]))
        self.pending[rid] = 0
        actual = self.base.add_request(rid, prompt, *args, **kwargs)
        require(
            type(actual) is str
            and _actual_id(actual, self.admitted) == rid
            and actual not in self.internal,
            "unknown v1 internal request ID",
        )
        self.internal[actual] = rid
        return actual

    def has_unfinished_requests(self):
        return self.base.has_unfinished_requests()

    def abort_request(self, rid):
        return self.base.abort_request([rid])

    def step(self):
        require(bool(self.pending), "unexpected engine step")
        start = time.perf_counter_ns()
        items = self.base.step()
        end = time.perf_counter_ns()
        delivered = {}
        for item in items:
            key = item.request_id
            require(
                key in self.pending and key not in delivered and len(item.outputs) == 1,
                "unknown engine commit",
            )
            count = len(item.outputs[0].token_ids)
            delta = count - self.pending[key]
            require(delta > 0, "empty or regressing commit")
            delivered[key] = delta
            if item.finished:
                del self.pending[key]
            else:
                self.pending[key] = count
        self.calls.append((start, end, delivered))
        if self._on_step is not None:
            self._on_step()  # Includes prefill steps with no visible tokens.
        return items


def _actual_id(req, admitted):
    # vLLM v1 may add a uniqueness suffix after frontend submission.
    if req in admitted:
        return req
    head, sep, suffix = req.rpartition("-")
    require(
        sep and re.fullmatch(r"[0-9a-f]{8}", suffix) and head in admitted,
        "worker received foreign request",
    )
    return head


def _trace(raw, batch):
    """Join physical scheduler work to exact synchronous frontend calls, not token timing estimates."""
    admitted = batch.admitted
    mapping, remaining, fingerprints, steps = {}, {}, [], []
    cursor = 0
    delivered = set()
    for entry in raw["rows"]:
        start, end = entry["start_ns"], entry["end_ns"]
        while cursor < len(batch.calls) and batch.calls[cursor][1] < start:
            cursor += 1
        require(cursor < len(batch.calls), "worker step outside frontend")
        left, right, commits = batch.calls[cursor]
        require(left <= start < end <= right, "asynchronous worker step or different clock")
        # A frontend call must not hide multiple scheduler steps on one rank.
        cursor += 1
        for key, (n, pin) in entry["new"].items():
            require(key in batch.internal, "unexpected worker request ID")
            rid = batch.internal[key]
            slot, tag, ids = admitted[rid]
            require(
                key not in mapping and rid not in mapping.values() and ids == pin,
                "different rank input",
            )
            mapping[key] = rid
            remaining[key] = n
            fingerprints.append([slot, tag, ids])
        sampled = entry["sampled"]
        if sampled is not None:
            # The runner can include an idle slot with no output. Never drop
            # tokens from an unscheduled request when joining the rank trace.
            require(
                type(sampled) is dict
                and all(
                    type(count) is int and count >= 0 and (count == 0 or key in entry["counts"])
                    for key, count in sampled.items()
                ),
                "invalid or unscheduled worker sample",
            )
        slots = []
        for key, total in entry["counts"].items():
            require(key in mapping, "unobserved worker prompt")
            rid = mapping[key]
            out = commits.get(rid, 0)
            if out:
                delivered.add((cursor - 1, rid))
            n = remaining[key]
            draft = entry["drafts"].get(key, 0)
            if n:
                require(0 < total <= n and not draft, "unsupported mixed or invalid prefill")
                prefill = total
                remaining[key] -= total
            else:
                require(total == 1 + draft, "worker decode width does not match drafts")
                prefill = 0
            if sampled is not None:
                require(sampled.get(key, 0) == out, "worker and frontend output counts differ")
            slots.append([admitted[rid][0], prefill, draft, out])
        steps.append(dict(start_ns=start, end_ns=end, slots=sorted(slots)))
    expected = {
        (i, key)
        for i, (_, _, commits) in enumerate(batch.calls)
        for key in commits
        if key in mapping.values()
    }
    require(
        delivered == expected and not any(remaining.values()),
        "unmatched commit or incomplete rank input",
    )
    return dict(
        inputs_sha256=digest(sorted(fingerprints)),
        steps=steps,
        **{k: raw[k] for k in ("rank", "replica", "stage", "lane")},
    )


class _Worker:
    def __init__(self, owner, rank):
        self.owner, self.rank = owner, rank

    def state(self):
        if self.owner.exits is not None:
            require(self.rank not in self.owner.done, "released worker")
            return deepcopy(self.owner.final[self.rank])
        return self.owner.all("state")[self.rank]

    def read_execution(self, index):
        return self.owner.consume(self.rank, index)

    def enable_patch(self, pin):
        require(bound_sha(pin), "missing approved patch pin")
        row = self.owner.all("enable", self.rank, pin)[self.rank]
        require(row["patch_sha256"] == pin, "patch not active")

    def disable_patch(self):
        row = self.owner.all("disable", self.rank)[self.rank]
        require(row["patch_sha256"] is None, "patch still active")

    def release(self):
        owner = self.owner
        require(self.rank not in owner.done, "duplicate worker release")
        if owner.exits is None:
            owner.final = owner.all("state")
            owner.exits = owner.all("release")
        owner.done.add(self.rank)
        return deepcopy(owner.exits[self.rank])


class _Owner:
    def __init__(self, engine, sample, timeout, n):
        self.base = engine
        self.engine = _Engine(engine, sample)
        self.sample, self.timeout, self.n = sample, timeout, n
        self.done = set()
        self.closed = False
        self.session = uuid.uuid4().hex
        self.exits = None
        self.index = 0
        self.queue = {}
        self.read_failed = False

    def call(self, op, *args):
        require(not self.closed, "probe closed")
        return rpc(self.base, dispatch, op, self.sample, args, timeout_s=self.timeout)

    def all(self, op, *args):
        return _ordered(self.call(op, *args), self.n)

    def workers(self):
        return [_Worker(self, i) for i in range(self.n)]

    def trace(self, raw):
        return _trace(raw, self.engine)

    def consume(self, rank, index):
        require(
            not self.closed
            and not self.read_failed
            and type(rank) is int
            and 0 <= rank < self.n
            and type(index) is int
            and index == self.index
            and not self.engine.pending,
            "already read, skipped, failed or active group",
        )
        if not self.queue:
            require(
                self.engine.calls and not self.engine.has_unfinished_requests(),
                "no completed group",
            )
            # Each worker drains its recorder in read(). Never expose a prefix
            # of the batch or retry drained recorders after a later rank fails.
            self.read_failed = True
            replies = self.all("read", index)
            staged = {}
            for i, raw in enumerate(replies):
                pin = self.metadata[i]["state"]["activation_sha256"]
                where = self.metadata[i]["where"]
                require(
                    raw["activation"] == pin
                    and type(raw["index"]) is int
                    and raw["index"] == index
                    and all(
                        type(raw[k]) is int and raw[k] == where[k]
                        for k in ("rank", "replica", "stage", "lane")
                    ),
                    "stale worker result or rank mapping drift",
                )
                staged[i] = dict(
                    sample_sha256=self.sample,
                    activation_sha256=pin,
                    group_index=index,
                    rank=self.trace(raw),
                )
            self.queue = staged
            self.read_failed = False
        require(rank in self.queue, "rank already read")
        item = self.queue.pop(rank)
        if not self.queue:
            self.engine.clear()
            self.index += 1
        return item

    def close(self):
        if not self.closed:
            if self.exits is None:
                self.call("abort", self.session)
            self.closed = True


def attach(
    engine, *, sample_sha256, arm, config, chunked_prefill, worker_pins, timeout_s=30, patch=None
):
    """Install only on an already authorized, dedicated, synchronous local engine."""
    require(
        bound_sha(sample_sha256)
        and type(chunked_prefill) is bool
        and worker_pins.keys() == {"worker", "runner"}
        and all(map(bound_sha, worker_pins.values()))
        and (patch is None or callable(patch))
        and not engine.has_unfinished_requests(),
        "unbound rank source or active engine",
    )
    n = arm["devices"]
    require(
        type(n) is int
        and n > 0
        and n == config["tp"] * config["pp"] * config["dp"]
        and config["prefix_cache"] == 0,
        "unknown worker layout or cached benchmark",
    )
    owner = _Owner(engine, sample_sha256, timeout_s, n)
    contract = dict(
        session=owner.session,
        probe_sha256=code_pin(),
        sample_sha256=sample_sha256,
        clock_sha256=clock_domain(),
        devices=n,
        arm_sha256=digest(arm),
        settings=dict(config, chunked_prefill=chunked_prefill),
        settings_sha256=digest(dict(config=config, chunked_prefill=chunked_prefill)),
        worker_pins=worker_pins,
    )
    try:
        replies = owner.call("attach", contract, patch)
        owner.contract = deepcopy(contract)
        owner.metadata = sorted(replies, key=lambda r: r["where"]["rank"])
        ranks = [r["where"] for r in owner.metadata]
        _ordered(ranks, n)
        require(
            len({r["device"] for r in ranks}) == n
            and all(r["state"]["quiescent"] and r["state"]["patch_sha256"] is None for r in replies)
            and all(r["base"]["contract"] == digest(contract) for r in replies),
            "aliased devices, busy engine or modified workers",
        )
    except BaseException:
        owner.close()
        raise
    return owner


def _inspect(engine, sample, worker_pins, timeout, session, action, factory=None, pin=None):
    require(
        bound_sha(sample)
        and worker_pins.keys() == {"worker", "runner"}
        and all(map(bound_sha, worker_pins.values()))
        and engine.has_unfinished_requests() is False,
        "dirty or unidentified engine",
    )
    rows = rpc(engine, inspect_rank, sample, session, action, factory, pin, timeout_s=timeout)
    n = len(rows)
    ordered = _ordered(rows, n)
    require(
        len({r["device"] for r in rows}) == n
        and len({(r["replica"], r["stage"], r["lane"]) for r in rows}) == n
        and len({r["activation_sha256"] for r in rows}) == n
        and all(
            r["world"] == n
            and r["sample_sha256"] == sample
            and r["clock_sha256"] == clock_domain()
            and r["probe_sha256"] == code_pin()
            and r["source"] == worker_pins
            and bound_sha(r["activation_sha256"])
            and r["state_sha256"]
            == digest(
                {k: v for k, v in r.items() if k not in ("activation_sha256", "state_sha256")}
            )
            and r["settings"] == rows[0]["settings"]
            and r["policy"] == rows[0]["policy"]
            and r["settings"]["dp"] * r["settings"]["pp"] * r["settings"]["tp"] == n
            and all(
                type(r[k]) is int and 0 <= r[k] < r["settings"][d]
                for k, d in (("replica", "dp"), ("lane", "tp"), ("stage", "pp"))
            )
            for r in rows
        ),
        "unexpected rank source, topology, effective settings or clock",
    )
    return ordered


def inspect_workers(engine, *, sample_sha256, worker_pins, timeout_s=30):
    """Return fresh non-mutating activation evidence for screening or quality."""
    return _inspect(engine, sample_sha256, worker_pins, timeout_s, None, "inspect")


@contextmanager
def quality_patch(
    engine, *, name, sample_sha256, worker_pins, patch=None, patch_sha256=None, timeout_s=30
):
    """Enable an approved quality arm only, undo it on every quiescent exit."""
    require(
        name in ("old_best", "new_native", "new_optimized")
        and (
            (patch is None and patch_sha256 is None)
            or (name == "new_optimized" and callable(patch) and bound_sha(patch_sha256))
        ),
        "quality patch restricted to the approved candidate",
    )
    args = (engine, sample_sha256, worker_pins, timeout_s, uuid.uuid4().hex)
    baseline = _inspect(*args, "inspect")
    require(all(r["patch_sha256"] is None for r in baseline), "unclean quality worker")
    try:
        active = baseline if patch is None else _inspect(*args, "enable", patch, patch_sha256)
        require(
            all(r["patch_sha256"] == patch_sha256 for r in active)
            and [r["state_sha256"] for r in baseline]
            == [
                digest(
                    {
                        k: (None if k == "patch_sha256" else v)
                        for k, v in r.items()
                        if k not in ("activation_sha256", "state_sha256")
                    }
                )
                for r in active
            ],
            "changed quality worker or failed activation",
        )
        yield deepcopy(active)
    finally:
        end = _inspect(*args, "inspect" if patch is None else "disable")
        require(
            [r["state_sha256"] for r in baseline] == [r["state_sha256"] for r in end],
            "quality worker restore failed",
        )
