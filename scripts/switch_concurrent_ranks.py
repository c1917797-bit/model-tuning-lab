"""Read-only AsyncLLM rank attestations outside the timed request windows."""

import asyncio
from concurrent.futures import TimeoutError as FutureTimeout
from copy import deepcopy
import json
from pathlib import Path
import time

import switch_ascend_probe_worker as worker
from switch_concurrent_source import checked
from switch_trial import digest, require
from switch_tuning import bound_sha


_IMAGES = Path(__file__).resolve().parents[1] / "configs/switch_ascend_images.json"
_COORDS = ("rank", "replica", "stage", "lane")


def _check(snapshot, start, source, patch, seen):
    version = checked(source)["version"]
    pins = json.loads(_IMAGES.read_bytes())[version]["sources"]
    cfg = dict(start["config"], chunked_prefill=start["chunked_prefill"])
    expected = worker.expected_settings(cfg)
    n = cfg["dp"] * cfg["pp"] * cfg["tp"]
    require(
        type(snapshot) is dict
        and snapshot.keys() == {"settings", "policy", "clock_sha256", "ranks"}
        and bound_sha(snapshot["clock_sha256"])
        and (patch is None or bound_sha(patch))
        and digest(snapshot["settings"]) == digest(expected)
        and type(snapshot["ranks"]) is list
        and len(snapshot["ranks"]) == n == len(start["ranks"]),
        "invalid service rank inventory",
    )
    policy = snapshot["policy"]
    modes = ("FULL", "PIECEWISE", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE")
    require(
        type(policy) is dict
        and policy.keys()
        == {"graph_mode", "kv_cache_memory_bytes", "mamba_cache_mode", "scheduled_tokens"}
        and policy["graph_mode"] in (modes if expected["graph"] else ("NONE",))
        and policy["mamba_cache_mode"] in (("none", None) if version == "0.23.0" else ("none",))
        and type(policy["scheduled_tokens"]) is int
        and policy["scheduled_tokens"] == expected["max_num_batched_tokens"]
        and type(policy["kv_cache_memory_bytes"]) is int
        and policy["kv_cache_memory_bytes"] == expected["kv_cache_memory_bytes"],
        "unexpected service execution policy",
    )
    devices = set()
    probe = worker.code_pin()
    seen.update((probe, patch, snapshot["clock_sha256"], pins["worker"], pins["runner"]))
    seen.update(
        r["state_sha256"]
        for r in snapshot["ranks"]
        if type(r) is dict and bound_sha(r.get("state_sha256"))
    )
    for i, (row, launch) in enumerate(zip(snapshot["ranks"], start["ranks"])):
        require(
            type(row) is dict
            and all(type(row.get(k)) is int for k in ("device", "pid", *_COORDS))
            and row["pid"] > 0
            and row["device"] >= 0
            and row["device"] not in devices
            and row["rank"] == i
            and all(row[k] == launch[k] for k in _COORDS),
            "different service worker coordinates or device",
        )
        devices.add(row["device"])
        state = dict(
            **{k: row[k] for k in _COORDS},
            device=row["device"],
            pid=row["pid"],
            world=n,
            sample_sha256=start["sample_sha256"],
            settings=expected,
            policy=policy,
            clock_sha256=snapshot["clock_sha256"],
            source={k: pins[k] for k in ("worker", "runner")},
            probe_sha256=probe,
            patch_sha256=patch,
        )
        activation = row.get("activation_sha256")
        require(
            bound_sha(activation)
            and activation not in seen
            and digest(dict(state, patch_sha256=None)) == launch["before_sha256"]
            and digest(row)
            == digest(dict(state, state_sha256=digest(state), activation_sha256=activation)),
            "unbound or repeated service worker proof",
        )
        seen.add(activation)


def _known(start):
    return {start["activation_sha256"], start["sample_sha256"]} | {
        row[k] for row in start["ranks"] for k in ("before_sha256", "activation_sha256")
    }


def verify(before, after, start, source, patch_sha256, seen):
    """Replay without consulting the reviewing machine's clock or accelerator."""
    proofs = seen | _known(start)
    for snapshot in (before, after):
        _check(snapshot, start, source, patch_sha256, proofs)
    seen.update(row["activation_sha256"] for s in (before, after) for row in s["ranks"])


def _remaining(deadline_ns):
    left = deadline_ns - time.perf_counter_ns()
    if left <= 0:
        raise TimeoutError("service rank inspection deadline")
    return left / 1e9


def read(handle, start, source, patch_sha256, deadline_ns):
    """Run on a control thread while the serving thread owns the AsyncLLM loop."""
    engine, loop = handle.engine_client, handle.engine_loop
    try:
        current = asyncio.get_running_loop()
    except RuntimeError:
        current = None
    require(
        type(deadline_ns) is int and loop is not current and loop.is_running(),
        "need a running service loop on a different thread",
    )
    _remaining(deadline_ns)
    clock = worker.clock_domain()
    strict = checked(source)["version"] == "0.30.0"
    policy = worker.execution_policy(engine.vllm_config, strict=strict)
    settings = worker._effective(engine)
    rpc = engine.collective_rpc(
        worker.inspect_rank,
        args=(start["sample_sha256"], None, "inspect"),
        timeout=_remaining(deadline_ns),
    )
    try:
        future = asyncio.run_coroutine_threadsafe(rpc, loop)
    except BaseException:
        rpc.close()
        raise
    try:
        rows = future.result(timeout=_remaining(deadline_ns))
    except (TimeoutError, FutureTimeout) as exc:
        future.cancel()
        raise TimeoutError("service rank inspection deadline") from exc
    require(
        handle.engine_client is engine
        and handle.engine_loop is loop
        and policy == worker.execution_policy(engine.vllm_config, strict=strict)
        and digest(settings) == digest(worker._effective(engine))
        and type(rows) is list
        and all(type(r) is dict and type(r.get("rank")) is int for r in rows),
        "service engine changed during rank inspection",
    )
    result = dict(
        clock_sha256=clock,
        settings=settings,
        policy=policy,
        ranks=sorted(deepcopy(rows), key=lambda r: r["rank"]),
    )
    _check(result, start, source, patch_sha256, _known(start))
    _remaining(deadline_ns)
    return result
