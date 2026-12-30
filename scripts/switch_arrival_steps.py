"""Reconcile mixed arrivals with observed scheduler windows, never kernel timings.

Run after switch_arrival_capture.measure and the normal paired activation checks.
The seal detects drift, not fabrication by the owner of the synchronized clocks.
Only first/last visibility is recorded by the stream. Intermediate token visibility
and cache provenance are outside this scheduler trace.
"""

import switch_joint_contract as jc
import switch_joint_evidence as evidence
import switch_rewrite_execution as engine
from switch_trial import digest, require
from switch_tuning import bound_sha


SCHEMA = "switch-arrival-steps/v1"


def seal(batch):
    """Return trace_sha256 for this activation, including every idle rank."""
    data = batch["arrival_steps"]
    return digest(
        [
            data["schema"],
            batch["sample_id"],
            batch["runtime_sha256"],
            batch["activation"],
            batch["rank_proofs"],
            batch["requests"],
            data["ranks"],
        ]
    )


def _ordered(requests):
    jobs = sorted(
        (row["arrival_ms"], i, j) for i, group in enumerate(requests) for j, row in enumerate(group)
    )
    return [requests[i][j] for _, i, j in jobs]


def _inputs(rows, slots):
    return digest(
        [
            [
                j,
                rows[j]["id"],
                rows[j]["prompt_sha256"],
                rows[j]["input_tokens"],
                rows[j]["cached_tokens"],
            ]
            for j in sorted(slots)
        ]
    )


def inputs(requests, slots):
    """Bind the assigned global ordinals to actual inputs; idle ranks use digest([])."""
    rows = _ordered(requests)
    slots = list(slots)
    require(
        all(engine._int(j) and j < len(rows) for j in slots) and len(set(slots)) == len(slots),
        "invalid assigned slots",
    )
    return _inputs(rows, slots)


def _union(intervals):
    merged = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(merged[-1][1], b)
        else:
            merged.append((a, b))
    return merged


def _bounds(row, cfg):
    # Dispatch is absolute in the arm clock; the stream fields are relative
    # to the scheduled arrival. Round only after restoring the common origin.
    at = row["arrival_ms"]
    dispatch = round(row["dispatch_ms"] * 1e6)
    first, last, end = (round((at + row[k]) * 1e6) for k in ("first_ms", "last_ms", "end_ms"))
    require(
        0 <= round(at * 1e6) <= dispatch <= first < last <= end < 3600 * 10**9,
        "invalid arrival clock",
    )
    hits, length = row["cached_tokens"], row["input_tokens"]
    require(
        engine._int(hits) and hits < length and (not hits or cfg["prefix_cache"]),
        "unsupported full cache hit or inconsistent APC count",
    )
    if "max_model_len" in cfg:
        require(length + row["tokens"] + cfg["mtp"] <= cfg["max_model_len"], "context overflow")
    return dispatch, first, last


def _replica(replica, ranks, rows, cfg, chunked, out):
    work = [step["slots"] for step in ranks[0][0]["steps"]]
    assigned = {s[0] for slots in work for s in slots}
    require(all(j < len(rows) and out[j] is None for j in assigned), "unknown or repeated DP slot")
    pin = _inputs(rows, assigned)
    workers = [rank for lanes in ranks for rank in lanes]
    for rank in workers:
        require(rank["inputs_sha256"] == pin, "rank used different inputs")
        require([s["slots"] for s in rank["steps"]] == work, "rank scheduler disagreement")

    left = {j: rows[j]["input_tokens"] - rows[j]["cached_tokens"] for j in assigned}
    produced = dict.fromkeys(assigned, 0)
    clocks = {j: _bounds(rows[j], cfg) for j in assigned}
    previous, live = {}, []
    for i, slots in enumerate(work):
        start, end = engine._clocks(ranks, i)
        windows = _union((r["steps"][i]["start_ns"], r["steps"][i]["end_ns"]) for r in workers)
        require(
            len({s[0] for s in slots}) == len(slots) <= min(cfg["batch"], cfg["max_num_seqs"]),
            "duplicate slot or step width exceeded",
        )
        demand = 0
        for j, prefill, draft, emitted in slots:
            dispatch, first, last = clocks[j]
            require(dispatch <= start < end <= last, "step outside request clock")
            if out[j] is None:
                live.append((start, 1))
                out[j] = dict(replica=replica, prefill=[], decode=[])
            if left[j]:
                # The remaining step budget can truncate a chunk in a mixed step.
                require(
                    0 < prefill <= min(cfg["prefill_chunk"], left[j])
                    if chunked
                    else prefill == left[j],
                    "invalid prefill chunk",
                )
                left[j] -= prefill
                require(
                    draft == 0 and emitted == int(not left[j]) and end <= first,
                    "wrong first token, phase or visibility",
                )
                demand += prefill
                out[j]["prefill"].extend(windows)
            else:
                # The next forward depends on the decision at the previous
                # stage's exit, not the client's (potentially delayed) read.
                require(
                    previous[j] <= start
                    and prefill == 0
                    and draft <= cfg["mtp"]
                    and 1 <= emitted <= 1 + draft,
                    "invalid decode dependency or speculative width",
                )
                demand += 1 + draft
                out[j]["decode"].extend(windows)
            previous[j] = end
            produced[j] += emitted
            require(produced[j] <= rows[j]["tokens"], "extra output or retired slot")
            if produced[j] == rows[j]["tokens"]:
                live.append((end, -1))
        require(demand <= cfg["max_num_batched_tokens"], "scheduler token budget exceeded")
    for j in assigned:
        require(not left[j] and produced[j] == rows[j]["tokens"], "missing input or decode steps")
        for phase in ("prefill", "decode"):
            out[j][phase] = _union(out[j][phase])
    # Waiting or paused slots stay resident, including across PP bubbles.
    count = 0
    for _, delta in sorted(live):
        count += delta
        require(count <= cfg["max_num_seqs"], "too many resident sequences")


def verify(case, cfg, batch):
    """Return one pair of physical interval unions per globally ordered request."""
    data = batch.get("arrival_steps")
    engine._fields(data, "schema ranks trace_sha256")
    require(
        bound_sha(batch.get("sample_id"))
        and bound_sha(batch.get("runtime_sha256"))
        and type(batch.get("activation")) is dict
        and type(batch.get("rank_proofs")) is dict
        and type(batch.get("requests")) is list,
        "missing arm, runtime, rank proofs or stream",
    )
    require(data["schema"] == SCHEMA and data["trace_sha256"] == seal(batch), "stale arrival trace")
    require(case.get("traffic") is not None and "hypic_replay" not in case, "need timed arrivals")
    chunked = jc.prefill_mode(case)
    if "chunked_prefill" in cfg:
        require(
            "chunked_prefill" in case and cfg["chunked_prefill"] is chunked,
            "changed activation prefill mode",
        )
    else:
        cfg = jc.activation_settings(case, cfg)
    shape = tuple(cfg[k] for k in ("dp", "pp", "tp"))
    require(
        all(engine._int(x, 1) for x in shape)
        and all(
            engine._int(cfg[k], 1)
            for k in ("batch", "max_num_seqs", "max_num_batched_tokens", "prefill_chunk")
        )
        and engine._int(cfg["mtp"])
        and ("max_model_len" not in cfg or engine._int(cfg["max_model_len"], 1))
        and engine._int(cfg["prefix_cache"])
        and cfg["prefix_cache"] <= 1,
        "invalid scheduler settings",
    )
    dp, pp, tp = shape
    physical = data["ranks"]
    require(type(physical) is list and len(physical) == dp * pp * tp, "incomplete arrival ranks")
    evidence.check_activation(batch, batch["sample_id"], cfg, batch["runtime_sha256"], set())
    coords = {}
    for number, rank in enumerate(physical):
        coord = engine._trace(rank, {"start_ns": 0}, shape)
        require(
            engine._int(rank["rank"]) and rank["rank"] == number and coord not in coords,
            "duplicate, missing or unordered rank",
        )
        coords[coord] = rank
    rows = _ordered(batch["requests"])
    out = [None] * len(rows)
    for replica in range(dp):
        ranks = [[coords[replica, stage, lane] for lane in range(tp)] for stage in range(pp)]
        _replica(replica, ranks, rows, cfg, chunked, out)
    require(out and all(out), "missing DP assignment")
    return out
