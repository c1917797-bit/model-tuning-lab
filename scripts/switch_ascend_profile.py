"""Authorized vLLM profiling on a private engine. Importing does not load device runtime."""

from copy import deepcopy
import time
import uuid

import switch_reprofile as rp
import switch_profile_chunks as chunks
import switch_profile_export as export
from switch_trial import digest, require
import switch_ascend_profile_worker as backend
from switch_tuning import bound_sha


def _export(folder, device, windows, *, local_rank=None):
    """Select the same original that reprofile will read. Never rescale or synthesize clocks."""
    files = list(folder.rglob("*.csv"))
    for family in rp.profile.ms.FAMILIES:
        found = [p for p in files if p.name.lower().startswith(family)]
        if found:
            break
    require(len(found) == 1, "missing or ambiguous task CSV")
    path = found[0]
    require(
        path.resolve() == path.absolute()
        and path.is_file()
        and 0 < path.stat().st_size <= 512 * 1024**2,
        "linked, missing or oversized task CSV",
    )
    pin = rp.profile._sha(path)
    require(
        windows
        and {"prefill", "decode"}
        <= {w["phase"] for w in windows}
        <= {"prefill", "mixed", "decode"},
        "incomplete measurement windows",
    )
    if local_rank is not None:
        export.validate(path, device=device, local_rank=local_rank, windows=windows)
        require(pin == rp.profile._sha(path), "concurrent profiler export")
        return pin
    timelines, ignored = rp.profile.ms.read_tasks([path])
    require(
        set(timelines) == {device} and not ignored.get("untimed"),
        "wrong device or untimed profiling rows",
    )
    events = iter(timelines[device])
    for w in windows:
        # Capture uses a device sync before and after each window. At least one real
        # task must lie fully within every measured step in this absolute clock.
        for start, end, _, _ in events:
            if w["start_ns"] <= start < end <= w["end_ns"]:
                break
            require(start < w["end_ns"], "wrong capture clock or empty step")
        else:
            raise ValueError("no device task inside profiling window")
    require(pin == rp.profile._sha(path), "concurrent profiler export")
    return pin


def _rpc(engine, *args, timeout_s):
    from switch_ascend_probe import rpc

    return rpc(engine, backend.dispatch, *args, timeout_s=timeout_s)


def _command(engine, run, count, rank, action, args, timeout):
    rows = _rpc(engine, run, rank, action, args, timeout_s=timeout)
    picked = [r for r in rows if r is not None]
    expected = set(range(count)) if rank is None else {rank}
    require(
        len(rows) == count
        and len(picked) == len(expected)
        and {r["rank"] for r in picked} == expected
        and all(type(r["rank"]) is int and r["run_id"] == run for r in picked),
        "incomplete or stale worker RPC",
    )
    return {r["rank"]: r["value"] for r in picked}


def _sampling(**kwargs):
    from vllm import SamplingParams

    return SamplingParams(**kwargs)


class _Member:
    def __init__(self, owner, rank):
        self.owner, self.rank = owner, rank
        self.windows = []

    def call(self, action, *args):
        return self.owner.command(action, *args, rank=self.rank)[self.rank]

    def state(self):
        return self.call("state")

    def read_window(self, index):
        event = self.call("read_window", index)
        self.owner.confirm(event.pop("replica"), event.pop("scheduled"), event.get("slots"))
        if event["phase"] != "warmup":
            self.windows.append(deepcopy(event))
        return event

    def start_capture(self, folder):
        self.folder = folder
        self.call("start_capture", str(folder.absolute()))

    def capture_step(self):
        self.call("capture_step")

    def stop_capture(self):
        proof = self.call("stop_capture")
        # A separate frontend numbers its workers from zero. The exporter
        # signs the original local rows, never the projected global rank.
        original = [dict(w, rank=self.owner.local_rank(self.rank)) for w in self.windows]
        require(
            self.windows
            and proof["steps_sha256"] == digest(original)
            and proof["device"] == self.windows[0]["device"]
            and _export(
                self.folder,
                proof["device"],
                self.windows,
                local_rank=self.owner.local_rank(self.rank) if self.owner.bind_layout else None,
            )
            == proof["csv_sha256"],
            "rank export, step or device changed",
        )
        return proof

    def release(self):
        return self.call("release")


class Session:
    """switch_cycle_profile owner. launch is a trusted, authorized factory of isolated engines."""

    def __init__(
        self,
        run_id,
        settings,
        *,
        launch,
        inspect,
        close,
        prompts,
        worker_pins,
        timeout_s=120,
        bind_layout=False,
    ):
        require(
            all(callable(fn) for fn in (launch, inspect, close))
            and type(bind_layout) is bool
            and type(timeout_s) in (float, int)
            and 0 < timeout_s <= 600
            and type(worker_pins) is dict
            and worker_pins.keys() == {"worker", "runner"}
            and all(map(bound_sha, worker_pins.values()))
            and all(type(settings[k]) is int and settings[k] > 0 for k in ("tp", "dp", "pp")),
            "invalid engine lifecycle or deadline",
        )
        self.run = run_id
        self.bind_layout = bind_layout
        self.settings = deepcopy(settings)
        self.worker_pins = deepcopy(worker_pins)
        self.count = settings["tp"] * settings["dp"] * settings["pp"]
        self.prompts = tuple(tuple(row) for row in prompts)
        require(
            0 < self.count <= 64
            and self.prompts
            and all(
                len(seq) > 1 and all(type(t) is int and t >= 0 for t in seq) for seq in self.prompts
            ),
            "empty or invalid profile input IDs",
        )
        self.start, self.inspect, self.close = launch, inspect, close
        self.timeout_s = timeout_s
        self.members, self.pending, self.internal = [], {}, {}
        self.lengths = list(map(len, self.prompts))
        self.chunk_plan = chunks.build(self.lengths, self.settings) if self.bind_layout else None
        self.next_step = 0
        self.engine = self.active = None
        self.started = self.closed = False

    def _timeout(self, action):
        left = self.deadline - time.monotonic()
        if action in ("release", "cleanup", "stop_capture"):
            left = max(left, min(5, self.timeout_s))
        if left <= 0:
            raise TimeoutError("profiling deadline exceeded")
        return left

    def command(self, action, *args, rank=None):
        return _command(
            self.engine, self.run, self.count, rank, action, args, self._timeout(action)
        )

    def local_rank(self, rank):
        return rank

    def _allocation(self):
        job, meter = self.engine.job, self.engine.meter
        require(
            meter.active["purpose"] in ("baseline", "reprofile")
            and meter.active["grant_sha256"] == digest(meter.grant)
            and job["resources"] == meter.grant["resources"],
            "profile lease or physical mapping changed",
        )
        return dict(
            grant_sha256=digest(meter.grant),
            lease_sha256=digest(meter.active),
            resources=list(job["resources"]),
        )

    def capture_layout(self, ranks):
        if self.allocation is None:
            return None
        stride = self.settings["tp"]
        return dict(
            **self.allocation,
            settings=deepcopy(self.settings),
            clock_sha256=self.clock,
            prompts=[dict(sha256=digest(seq), tokens=len(seq)) for seq in self.prompts],
            inputs_sha256=[
                digest(self.active["prompts"][i :: self.settings["dp"]])
                for i in range(self.settings["dp"])
            ],
            ranks=[
                dict(
                    rank=r["rank"],
                    replica=i // stride,
                    local_rank=self.local_rank(i),
                    device=r["device"],
                    physical=self.allocation["resources"][i // stride * stride + r["device"]],
                    activation_sha256=r["activation_sha256"],
                    **({"worker_sha256": r["worker_sha256"]} if self.settings["dp"] > 1 else {}),
                )
                for i, r in enumerate(ranks)
            ],
        )

    def state(self):
        observed = self.inspect(self.engine)
        require(
            not self.closed
            and (self.allocation is None or self._allocation() == self.allocation)
            and bound_sha(observed["identity_sha256"])
            and digest(observed["settings"]) == digest(self.settings)
            and self.clock == backend._clock(),
            "observed profile configuration or clock changed",
        )
        return dict(
            run_id=self.run,
            identity_sha256=observed["identity_sha256"],
            settings=deepcopy(observed["settings"]),
            clock_sha256=self.clock,
            released=False,
        )

    def launch(self):
        from switch_ascend_probe_worker import code_pin

        require(not self.started, "cannot reuse a profiling session")
        if self.bind_layout:
            require(
                self.settings["pp"] == 1
                and self.settings["mtp"] == 0
                and self.settings["prefix_cache"] == 0,
                "expected uncached synchronous profile layout",
            )
        self.started = True
        self.clock = backend._clock()
        self.deadline = time.monotonic() + self.timeout_s
        self.engine = self.start()
        require(self.engine.has_unfinished_requests() is False, "profile engine already busy")
        self.allocation = self._allocation() if self.bind_layout else None
        observed = self.state()
        self.active = dict(
            run_id=self.run,
            world=self.count,
            code_sha256=backend.code_sha256(),
            worker_pins=self.worker_pins,
            probe_sha256=code_pin(),
            treatment_sha256=digest(observed["settings"]),
            identity_sha256=observed["identity_sha256"],
            inputs_sha256=digest(self.prompts),
            settings=deepcopy(self.settings),
            prompts=[digest(seq) for seq in self.prompts],
            clock_sha256=self.clock,
        )
        if self.allocation is not None:
            self.active["allocation_sha256"] = digest(self.allocation)
        if self.chunk_plan:
            self.active.update(
                chunk_plan=self.chunk_plan, lengths=self.lengths, chunks_sha256=chunks.code_pin()
            )
        self.command("install", self.active)
        self.members = [_Member(self, i) for i in range(self.count)]

    def workers(self):
        return self.members

    def _submit(self, warmup):
        from switch_ascend_probe import _actual_id

        require(
            not self.pending and self.engine.has_unfinished_requests() is False,
            "unexpected concurrent request",
        )
        factory = getattr(self.engine, "sampling_factory", _sampling)
        self.internal.clear()
        self.limits, self.generated = {}, {}
        # Shorter requests decode during the longer prompts' remaining prefill steps.
        # Keep every warmup request live until the same final physical step.
        final = None
        if warmup and self.chunk_plan:
            final = chunks.frame(self.lengths, self.chunk_plan, self.chunk_plan["warmup"] - 1)
        for i, sequence in enumerate(self.prompts):
            key = "mst-profile-" + uuid.uuid4().hex
            limit = final[i][3] if final else (2 if warmup else chunks.OUTPUT_LIMIT)
            self.limits[key] = limit
            params = factory(
                n=1,
                seed=0,
                temperature=0.0,
                max_tokens=limit,
                ignore_eos=True,
                detokenize=False,
            )
            self.pending[key] = sequence
            actual = self.engine.add_request(key, {"prompt_token_ids": list(sequence)}, params)
            require(
                type(actual) is str
                and _actual_id(actual, self.pending) == key
                and actual not in self.internal,
                "unknown internal profiling request",
            )
            self.internal[actual] = digest(sequence)

    def confirm(self, replica, scheduled, frame):
        if self.bind_layout:
            require(
                scheduled == list(self.internal)[replica :: self.settings["dp"]],
                "different profiling request order",
            )
        if self.chunk_plan:
            require(
                digest(frame) == digest(self.frame[replica :: self.settings["dp"]]),
                "scheduler and frontend profile slots differ",
            )
        slots = self.observed.setdefault(replica, [])
        require(not slots or slots[0] == scheduled, "different TP or PP profile requests")
        slots.append(scheduled)
        if sum(map(len, self.observed.values())) == self.count:
            actual = [rid for schedules in self.observed.values() for rid in schedules[0]]
            require(
                set(self.observed) == set(range(self.settings["dp"]))
                and all(
                    len(v) == self.settings["tp"] * self.settings["pp"]
                    for v in self.observed.values()
                )
                and sorted(actual) == sorted(self.internal),
                "incomplete replica profile assignments",
            )

    def _accept_chunk(self, items):
        # A non-final prompt chunk has no visible token. Bind each actual
        # cumulative reply to its request, independently of response order.
        expected = {key: row[3] for key, row in zip(self.pending, self.frame) if row[3]}
        require(
            len(items) == len(expected) and {i.request_id for i in items} == set(expected),
            "unexpected or missing profile emission",
        )
        for item in items:
            key = item.request_id
            emitted = expected[key]
            finished = emitted == self.limits[key]
            require(
                tuple(item.prompt_token_ids) == self.pending[key]
                and type(item.num_cached_tokens) is int
                and item.num_cached_tokens == 0
                and item.finished is finished
                and len(item.outputs) == 1
                and item.outputs[0].index == 0
                and item.outputs[0].finish_reason == ("length" if finished else None),
                "cached, changed or prematurely finished profile request",
            )
            tokens = tuple(item.outputs[0].token_ids)
            require(
                len(tokens) == emitted <= self.limits[key]
                and tokens[:-1] == self.generated.get(key, ())
                and type(tokens[-1]) is int
                and tokens[-1] >= 0,
                "different cumulative profile output",
            )
            self.generated[key] = tokens
            if finished:
                self.pending.pop(key)

    def step(self, run_id, phase, index):
        require(self.run == run_id and not self.closed, "different profile run")
        if self.chunk_plan:
            require(
                index == self.next_step and phase == chunks.phase(self.chunk_plan, index),
                "unexpected chunked profiling step",
            )
            self.frame = chunks.frame(self.lengths, self.chunk_plan, index)
        if phase == "prefill" and (not self.chunk_plan or index == self.chunk_plan["warmup"]):
            require(not self.pending, "warmup not drained")
            if self.settings.get("prefix_cache"):
                require(self.engine.reset_prefix_cache() is not False, "prefix cache was not reset")
            self._submit(False)
        elif phase == "warmup" and not self.pending:
            self._submit(True)
        require(self.pending, "decode has no outstanding prefills")
        if self.chunk_plan:
            require(len(self.pending) == len(self.frame), "profile request finished early")
        self.observed = {}
        self.command("arm", phase, index, self.internal)
        items = self.engine.step()
        if self.chunk_plan:
            self._accept_chunk(items)
            self.next_step += 1
            return
        require(
            len(items) == len(self.pending) and {i.request_id for i in items} == set(self.pending),
            "partial or split scheduling step",
        )
        for item in items:
            require(
                tuple(item.prompt_token_ids) == self.pending[item.request_id]
                and len(item.outputs) == 1
                and item.outputs[0].token_ids,
                "different profiling requests or empty generation",
            )
            if item.finished:
                self.pending.pop(item.request_id)

    def release(self):
        require(not self.closed, "profile already released")
        engine = self.engine
        self.closed = True
        try:
            if engine is not None:
                try:
                    if self.pending:
                        engine.abort_request(list(self.pending))
                        self.pending.clear()
                finally:
                    if self.active is not None:
                        self.command("cleanup")
        finally:
            if engine is not None:
                require(self.close(engine) is True, "private profiling engine did not close")
        return dict(
            run_id=self.run,
            released=True,
            release_sha256=digest([self.active, time.monotonic_ns(), "engine-released"]),
        )
