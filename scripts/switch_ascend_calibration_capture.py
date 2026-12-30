"""One independently authorized calibration arm. Never produce a benchmark receipt."""

from copy import deepcopy
from hashlib import sha256
import time

import switch_rewrite_capture as collector
from switch_rewrite_dataset import WIDTHS
import switch_rewrite_engine as engine
import switch_rewrite_execution as execution
import switch_rewrite_timing as timing
import switch_ascend_replica_probe as replica_probe
from switch_trial import digest, require
from switch_tuning import bound_sha

SCHEMA = "switch-ascend-calibration-capture/v1"
NS = 10**9


def _positive(value):
    return type(value) is int and 0 < value < 2**63


def _contract(c, sample):
    patch, vocab, stops = c.get("patch_sha256"), c["vocab_size"], c["stop_ids"]
    mode = c.get("coordinated_dp", False)
    selected = c["name"] == "old_best" and mode
    require(
        type(mode) is bool
        and (not mode or (selected or c["name"] == "new_optimized") and c["config"]["dp"] > 1)
        and (
            bound_sha(c.get("old_best_evidence_sha256"))
            if selected
            else "old_best_evidence_sha256" not in c
        ),
        "invalid calibration replica mode",
    )
    require(
        bound_sha(sample)
        and c["name"] in ("new_native", "new_optimized", "old_best")
        and (patch is None or c["name"] == "new_optimized" and bound_sha(patch))
        and _positive(c["timeout_s"])
        and type(c["chunked_prefill"]) is bool
        and _positive(vocab)
        and stops
        and len(set(stops)) == len(stops)
        and all(type(t) is int and 0 <= t < vocab for t in stops)
        and c["config"]["prefix_cache"] == 0
        and "chunked_prefill" not in c["config"]
        and len(c["slots"]) == len(c["output_limits"]) == len(WIDTHS),
        "invalid calibration settings",
    )
    seen, ids = set(), set()
    for width, slots, limit in zip(WIDTHS, c["slots"], c["output_limits"]):
        require(
            len(slots) == width and _positive(limit) and limit >= 2, "incomplete calibration widths"
        )
        for slot in slots:
            pin, key = slot["prompt_sha256"], slot["id"]
            require(
                bound_sha(pin)
                and pin not in seen
                and bound_sha(slot["input_ids_sha256"])
                and type(key) in (str, int)
                and str(key).strip()
                and key not in ids
                and _positive(slot["input_tokens"]),
                "invalid or overlapping calibration slots",
            )
            seen.add(pin)
            ids.add(key)


def _keys(c, sample, i):
    return tuple(digest([SCHEMA, sample, i, slot]) for slot in c["slots"][i])


def _opened(c, raw, sample):
    start = raw["start"]
    require(("replicas" in raw) is c.get("coordinated_dp", False), "unexpected replica mode")
    if "replicas" in raw:
        proof = raw["replicas"]
        resources = [i for member in proof["probes"] for i in member["partition"]["resources"]]
        replica_probe.verify_binding(proof, start, resources)
    seen = {digest(c)}
    engine._launch(
        start, c["arm"], sample, engine.settings(c["config"], c["chunked_prefill"]), seen
    )
    active = raw["active_ranks"]
    require(len(active) == len(start["ranks"]), "missing active workers")
    for row, current in zip(start["ranks"], active):
        state = current["state_sha256"]
        require(
            bound_sha(state)
            and current["patch_sha256"] == c.get("patch_sha256")
            and (state != row["before_sha256"]) == bool(c.get("patch_sha256"))
            and digest(
                {k: v for k, v in current.items() if k not in ("patch_sha256", "state_sha256")}
            )
            == digest({k: v for k, v in row.items() if k != "before_sha256"}),
            "calibration worker activation drift",
        )
    return seen


def _verify_group(c, sample, start, i, group, outputs, previous):
    rows, begin = group["requests"], group["start_ns"]
    require(
        group.keys() == {"start_ns", "requests", "execution"}
        and _positive(begin)
        and previous < begin
        and len(rows) == len(outputs) == WIDTHS[i],
        "invalid calibration group",
    )
    cap = c["output_limits"][i]
    for slot, key, row, tokens in zip(c["slots"][i], _keys(c, sample, i), rows, outputs):
        require(
            row.keys()
            == {
                "request_sha256",
                "prompt_sha256",
                "input_ids_sha256",
                "input_tokens",
                "tokens",
                "answer_sha256",
                "first_ns",
                "last_ns",
                "visible_ns",
                "end_ns",
                "empty",
                "finish",
            }
            and row["request_sha256"] == key
            and row["prompt_sha256"] == slot["prompt_sha256"]
            and row["input_ids_sha256"] == slot["input_ids_sha256"]
            and _positive(row["input_tokens"])
            and row["input_tokens"] == slot["input_tokens"]
            and row["empty"] is False
            and _positive(row["tokens"])
            and row["tokens"] == len(tokens)
            and 2 <= len(tokens) <= cap
            and digest(tokens) == row["answer_sha256"]
            and all(type(t) is int and 0 <= t < c["vocab_size"] for t in tokens)
            and not set(c["stop_ids"]).intersection(tokens[:-1])
            and (
                row["finish"] == "stop"
                and tokens[-1] in c["stop_ids"]
                or row["finish"] == "length"
                and len(tokens) == cap
            )
            and all(_positive(row[k]) for k in ("first_ns", "last_ns", "end_ns"))
            and begin
            < row["first_ns"]
            < row["last_ns"]
            <= row["end_ns"]
            < begin + c["timeout_s"] * NS,
            "changed calibration request, token or clock",
        )
    execution.verify(
        group,
        c["config"],
        chunked=c["chunked_prefill"],
        sample=sample,
        activation=start["activation_sha256"],
        index=i,
    )
    if c.get("coordinated_dp"):
        execution.verify_routes(group, c["config"]["dp"])
    require(
        engine._coordinates(group["execution"]["ranks"]) == engine._coordinates(start["ranks"])
        and timing.analyze(group)["status"] == "complete",
        "different calibration rank coverage",
    )
    return max(row["end_ns"] for row in rows)


def verify(contract, raw, sample):
    """Check original private rank records after an independently checked settlement."""
    _contract(contract, sample)
    require(
        raw["schema"] == SCHEMA
        and "failure" not in raw
        and raw["sample_sha256"] == sample
        and raw["contract_sha256"] == digest(contract)
        and _positive(raw["started_ns"])
        and _positive(raw["released_ns"])
        and len(raw["groups"]) == len(raw["token_ids"]) == len(WIDTHS),
        "different calibration capture",
    )
    seen = _opened(contract, raw, sample)
    last = raw["started_ns"]
    for i, group in enumerate(raw["groups"]):
        last = _verify_group(contract, sample, raw["start"], i, group, raw["token_ids"][i], last)
    require(last < raw["released_ns"], "release before last calibration group")
    engine._exit(raw["start"], raw["end"], seen)
    return deepcopy(raw["groups"])


def _capture_group(c, prompts, sample, i, stream, read, guard):
    slots, keys = c["slots"][i], _keys(c, sample, i)
    opts = dict(
        request_sha256=keys,
        max_tokens=c["output_limits"][i],
        temperature=0,
        seed=0,
        ignore_eos=False,
    )
    outputs = [[] for _ in slots]

    def record(*args):
        events = stream(*args)
        try:
            for event in events:
                if "token_id" in event:
                    outputs[event["index"]].append(event["token_id"])
                yield event
        finally:
            events.close()

    timeout = c["timeout_s"] * NS
    group = collector._group(
        record,
        tuple(prompts),
        keys,
        {k: v["prompt_sha256"] for k, v in zip(keys, slots)},
        opts,
        timeout,
        encoding=dict(requests=dict(zip(keys, slots)), vocab_size=c["vocab_size"]),
        guard=guard,
    )
    guard()
    group["execution"] = deepcopy(read(i))
    require(time.perf_counter_ns() < group["start_ns"] + timeout, "expired calibration rank scan")
    return group, outputs


def capture(factory, contract, prompts, sample, guard):
    """Require a rank-runtime factory and an active external lease guard."""
    c = deepcopy(contract)
    _contract(c, sample)
    texts = deepcopy(prompts)
    require(
        len(texts) == len(WIDTHS)
        and all(
            len(batch) == len(slots)
            and all(
                sha256(text.encode("utf-8")).hexdigest() == slot["prompt_sha256"]
                for text, slot in zip(batch, slots)
            )
            for batch, slots in zip(texts, c["slots"])
        ),
        "changed calibration prompts",
    )
    guard()
    handle = factory(c["name"], sample)
    # Factory construction is inert. Reject the wrong extension before start can enable it.
    require(handle.patch == c.get("patch_sha256"), "unapproved calibration patch")
    release = handle.release
    raw = dict(
        schema=SCHEMA, contract_sha256=digest(c), sample_sha256=sample, groups=[], token_ids=[]
    )
    seen = None
    guard()
    raw["started_ns"] = previous = time.perf_counter_ns()
    try:
        live = handle.start()
        raw["start"] = deepcopy(live)
        if c.get("coordinated_dp"):
            raw["replicas"] = deepcopy(handle.owner.replica_evidence[sample])
        raw["active_ranks"] = deepcopy(handle.active)
        require(
            handle.patch == c.get("patch_sha256")
            and tuple(handle.owner.stop_ids) == tuple(c["stop_ids"]),
            "different patch or stop IDs",
        )
        seen = _opened(c, raw, sample)
        stream, read = engine._callbacks(handle, live, raw["start"])
        for i, batch in enumerate(texts):
            guard()
            group, outputs = _capture_group(c, batch, sample, i, stream, read, guard)
            previous = _verify_group(c, sample, raw["start"], i, group, outputs, previous)
            raw["groups"].append(group)
            raw["token_ids"].append(outputs)
    finally:
        raw["end"] = deepcopy(release())
        raw["released_ns"] = time.perf_counter_ns()
        if seen is not None:
            engine._exit(raw["start"], raw["end"], seen)
    guard()
    verify(contract, raw, sample)
    return raw
