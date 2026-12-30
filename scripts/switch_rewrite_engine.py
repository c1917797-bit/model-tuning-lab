"""Adapt an explicitly supplied local engine to the budgeted fixed-batch collector."""

from contextlib import contextmanager
from copy import deepcopy

import switch_rewrite_budget as budget
from switch_rewrite_execution import coordinated
from switch_rewrite_preflight import settings
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha


_COORDS = ("rank", "replica", "stage", "lane")
_OFF = ("prefix_cache", "apply_chat_template", "add_special_tokens", "profiling")
_WORKER = {
    *_COORDS,
    "before_sha256",
    "activation_sha256",
    "sample_sha256",
    "arm_sha256",
    "settings_sha256",
    "quiescent",
}
_START = {
    "arm",
    "config",
    "chunked_prefill",
    "sample_sha256",
    "measurement_purpose",
    "quiescent",
    "released",
    "activation_sha256",
    "ranks",
    *_OFF,
}


def _coordinates(rows):
    return [[row[k] for k in _COORDS] for row in rows]


def _fresh(pin, seen):
    require(bound_sha(pin) and pin not in seen, "missing or reused worker proof")
    seen.add(pin)


def _launch(start, spec, sid, expected_settings, seen):
    require(
        type(start) is dict
        and start.keys() == _START
        and start["sample_sha256"] == sid
        and start["measurement_purpose"] == "benchmark"
        and start["quiescent"] is True
        and start["released"] is False
        and all(start[k] is False for k in _OFF)
        and type(start["chunked_prefill"]) is bool,
        "unclean engine activation",
    )
    arm = digest(start["arm"])
    cfg = start["config"]
    actual = settings(cfg, start["chunked_prefill"])
    require(
        arm == digest(spec) and actual == expected_settings, "engine identity or settings drift"
    )
    ranks = start["ranks"]
    require(
        type(ranks) is list and len(ranks) == spec["devices"] == cfg["dp"] * cfg["pp"] * cfg["tp"],
        "missing launch rank",
    )
    coords = set()
    seen.update((sid, arm, actual))
    for i, row in enumerate(ranks):
        require(
            type(row) is dict
            and row.keys() == _WORKER
            and row["sample_sha256"] == sid
            and row["arm_sha256"] == arm
            and row["settings_sha256"] == actual
            and row["quiescent"] is True
            and bound_sha(row["before_sha256"])
            and type(row["rank"]) is int
            and row["rank"] == i,
            "invalid worker activation",
        )
        pos = tuple(row[k] for k in _COORDS[1:])
        require(
            pos not in coords
            and all(type(n) is int and 0 <= n < cfg[k] for n, k in zip(pos, ("dp", "pp", "tp"))),
            "inconsistent launch coordinates",
        )
        coords.add(pos)
        seen.add(row["before_sha256"])
        _fresh(row["activation_sha256"], seen)
    pin = start["activation_sha256"]
    require(
        pin == digest({k: v for k, v in start.items() if k != "activation_sha256"}),
        "unbound launch report",
    )
    _fresh(pin, seen)
    return dict(
        arm_sha256=arm,
        settings_sha256=actual,
        **{k: start[k] for k in _START - {"arm", "config", "chunked_prefill", "ranks"}},
    )


def _exit(start, end, seen):
    require(
        type(end) is dict
        and end.keys() == {"sample_sha256", "activation_sha256", "quiescent", "released", "ranks"}
        and end["sample_sha256"] == start["sample_sha256"]
        and end["activation_sha256"] == start["activation_sha256"]
        and end["quiescent"] is True
        and end["released"] is True
        and type(end["ranks"]) is list
        and len(end["ranks"]) == len(start["ranks"]),
        "incomplete engine release",
    )
    peaks = []
    for opened, closed in zip(start["ranks"], end["ranks"]):
        require(
            type(closed) is dict
            and closed.keys()
            == {
                "rank",
                "activation_sha256",
                "after_sha256",
                "release_sha256",
                "released",
                "peak_bytes",
            }
            and type(closed["rank"]) is int
            and closed["rank"] == opened["rank"]
            and closed["activation_sha256"] == opened["activation_sha256"]
            and closed["after_sha256"] == opened["before_sha256"]
            and closed["released"] is True
            and type(closed["peak_bytes"]) is int
            and closed["peak_bytes"] > 0,
            "missing worker release, rollback or peak",
        )
        _fresh(closed["release_sha256"], seen)
        peaks.append(closed["peak_bytes"])
    return peaks


def _callbacks(handle, live, start):
    generate, read = handle.generate, handle.read_execution
    topology = _coordinates(start["ranks"])
    frozen = digest(start)

    def guard(*, idle=True):
        require(
            (live["quiescent"] is True or (not idle and live["quiescent"] is False))
            and digest(dict(live, quiescent=True)) == frozen
            and handle.generate == generate
            and handle.read_execution == read,
            "live engine binding changed",
        )

    def stream(texts, options, deadline_ns):
        guard()
        events = generate(texts, options, deadline_ns)
        try:
            require(iter(events) is events, "expected a live engine stream")
            for event in events:
                guard(idle=False)
                yield event
        finally:
            if hasattr(events, "close"):
                events.close()
        guard()

    def execution(index):
        guard()
        group = read(index)
        guard()
        require(_coordinates(group["ranks"]) == topology, "worker mapping differs from launch")
        # The collector checks the actual sample, activation, IDs and scheduler
        # clocks. Never fill gaps here from prompts, expected IDs or the plan.
        return group

    return stream, execution


def collect_next(*, factory, audit, plan, **inputs):
    """Run one authorized section. The factory creates an inert handle, never a lease."""
    require(
        callable(factory)
        and callable(audit)
        and "activate" not in inputs
        and plan.get("scope") == "offline_engine"
        and plan.get("preflight", {}).get("engine_inputs_checked") is True
        and bound_sha(inputs.get("task_sha256")),
        "need checked engine plan, task, trusted factory and audit sink",
    )
    pins = plan["preflight"]["settings_sha256"].copy()
    seen = {digest(plan), inputs["task_sha256"], *pins.values()}
    for arm in plan["arms"].values():
        seen.update(v for k, v in arm.items() if k.endswith("_sha256") and type(v) is str)
    adapter = script_id("switch_rewrite_engine.py")

    @contextmanager
    def activate(name, spec, sid):
        handle = factory(name, sid)
        release = handle.release
        require(callable(release), "missing engine cleanup")
        proof = None
        completed = False
        extra = {}
        try:
            live = handle.start()
            start = deepcopy(live)
            proof = _launch(start, spec, sid, pins[name], seen)
            if name in coordinated(plan):
                from switch_ascend_replica_probe import capture_fixed

                extra["replica_binding"] = capture_fixed(
                    handle, start, inputs["task_manifest"], name
                )
            stream, proof["read_execution"] = _callbacks(handle, live, start)
            yield proof, stream
            completed = True
        finally:
            # Even a partially successful start or rejected proof owns cleanup.
            end = deepcopy(release())
            if proof is not None:
                peaks = _exit(start, end, seen)
                proof.update(released=end["released"], peak_bytes=peaks)
                audit(
                    dict(
                        schema="switch-rewrite-engine/v1",
                        adapter_sha256=adapter,
                        name=name,
                        task_sha256=inputs["task_sha256"],
                        completed=completed,
                        start=start,
                        end=end,
                        **extra,
                    )
                )

    return budget.collect_next(plan=plan, activate=activate, **inputs)
