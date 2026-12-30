"""Verify the executed scheduler steps behind a single fixed-width batch."""

from switch_trial import digest, require
from switch_tuning import bound_sha

SCHEMA = "switch-rewrite-execution/v1"
CONTROL_STUDY = "switch-ascend-control/v1"


def required(plan):
    """Engine measurements always need worker evidence. Tests can opt in."""
    tags = [arm.get("execution_schema") for arm in plan["arms"].values()]
    if any(t is not None for t in tags):
        require(all(t == SCHEMA for t in tags), "inconsistent execution schema")
        return True
    return plan["scope"] == "offline_engine"


def coordinated(plan):
    """Roles needing a metered external DP proof in the three-arm benchmark."""
    profiles = plan["preflight"].get("profiles", {})
    old, new = profiles.get("old") or {}, profiles.get("new") or {}
    incumbent = old.get("coordinated_dp", False)
    target = new.get("target_replicas", False)
    require(type(incumbent) is type(target) is bool, "ambiguous replica flag")
    if "control_study" in new:
        # Standalone source comparisons have a separate proof collector.
        require(not target, "target replica mode in source study")
        return set()
    configs = profiles.get("configs", {})
    if old.get("model", {}).get("architecture") == "qwen3_5":
        require(incumbent == (configs["old_best"]["dp"] > 1), "different incumbent replica mode")
    roles = {"old_best"} if incumbent else set()
    if new.get("model", {}).get("architecture") == "qwen3_5" or target:
        require(configs["new_native"]["dp"] == 1, "unexpected native replica mode")
        if configs["new_optimized"]["dp"] > 1:
            require(target, "unapproved target replicas")
            roles.add("new_optimized")
    return roles


def requires_routes(case, name):
    """This exact predicate binds a fixed arm to an audited slot-to-replica mapping."""
    return case.get("coordinated_dp") is True or (
        name == "new_optimized" and case.get("target_replicas") is True
    )


def check_group(plan, name, group, sample, activation, index):
    from switch_rewrite_preflight import _layout

    require("preflight" in plan, "execution trace needs preflight")
    case, cfg = _layout(plan["preflight"]["profiles"], name)
    if cfg["dp"] > 1 and requires_routes(case, name):
        verify_routes(group, cfg["dp"])
    return verify(
        group,
        cfg,
        chunked=case.get("chunked_prefill", True),
        sample=sample,
        activation=activation,
        index=index,
    )


def verify_routes(group, replicas):
    """Only for the explicit external round-robin controller, including idle replicas."""
    for rank in group["execution"]["ranks"]:
        steps = rank["steps"]
        expected = list(range(rank["replica"], len(group["requests"]), replicas))
        actual = [slot[0] for slot in steps[0]["slots"]] if steps else []
        require(actual == expected, "different external replica assignment")


def _int(value, minimum=0):
    return type(value) is int and minimum <= value < 2**63


def _fields(row, names):
    require(type(row) is dict and row.keys() == set(names.split()), "unexpected rank trace fields")


def _trace(rank, group, shape):
    """Check time domains and per-rank identity, including idle DP replicas."""
    _fields(rank, "rank replica stage lane inputs_sha256 steps")
    coord = tuple(rank[k] for k in ("replica", "stage", "lane"))
    require(all(_int(x) and x < limit for x, limit in zip(coord, shape)), "invalid rank topology")
    steps = rank["steps"]
    require(type(steps) is list, "missing scheduler steps")
    prev = group["start_ns"]
    for step in steps:
        _fields(step, "start_ns end_ns slots")
        start, end = step["start_ns"], step["end_ns"]
        require(
            _int(start) and _int(end) and prev <= start < end, "overlapping or invalid rank steps"
        )
        prev = end
        slots = step["slots"]
        require(
            type(slots) is list
            and slots
            and all(type(s) is list and len(s) == 4 and all(map(_int, s)) for s in slots),
            "invalid scheduler slots",
        )
    return coord


def _clocks(ranks, i):
    # A pipelined stage can overlap its predecessor. Its first work cannot
    # precede the previous stage's first work, or finish before upstream starts.
    windows = []
    for lanes in ranks:
        starts = [rank["steps"][i]["start_ns"] for rank in lanes]
        ends = [rank["steps"][i]["end_ns"] for rank in lanes]
        # The adapter must supply full worker-step windows, not disjoint
        # kernel fragments from different parts of a collective.
        require(max(starts) < min(ends), "disjoint TP worker steps")
        windows.append((min(starts), max(ends)))
    require(
        all(a <= c and b <= d for (a, b), (c, d) in zip(windows, windows[1:])),
        "pipeline causal order",
    )
    return windows[0][0], windows[-1][1]


def _replica(ranks, rows, cfg, chunked, first_visible):
    """Walk one logical schedule. Physical TP and PP participants must agree."""
    steps = ranks[0][0]["steps"]
    work = [s["slots"] for s in steps]
    assigned = [s[0] for s in work[0]] if work else []
    require(
        assigned == sorted(set(assigned)) and all(i < len(rows) for i in assigned),
        "invalid or repeated slot in first step",
    )
    limit, remainder = divmod(len(rows), cfg["dp"])
    require(
        limit <= len(assigned) <= min(limit + bool(remainder), cfg["batch"], cfg["max_num_seqs"]),
        "unbalanced or split first batch",
    )
    fingerprint = digest(
        [[j, rows[j]["request_sha256"], rows[j]["input_ids_sha256"]] for j in assigned]
    )
    for lanes in ranks:
        for rank in lanes:
            require(rank["inputs_sha256"] == fingerprint, "rank used different inputs")
            require([s["slots"] for s in rank["steps"]] == work, "rank scheduler disagreement")
    pending = {j: rows[j]["input_tokens"] for j in assigned}
    emitted = {j: 0 for j in assigned}
    last = {}
    for i, slots in enumerate(work):
        start, end = _clocks(ranks, i)
        if i == 0:
            require(start < first_visible, "late admission to fixed batch")
        require([slot[0] for slot in slots] == list(pending), "split, missing or retired slot")
        demand = 0
        for j, prefill, draft, out in slots:
            row = rows[j]
            remaining = pending[j]
            require(end <= row["end_ns"], "step after request completion")
            if remaining:
                need = min(cfg["prefill_chunk"], remaining) if chunked else remaining
                require(
                    prefill == need
                    and draft == 0
                    and out == int(remaining == need and row["tokens"] > 0),
                    "wrong input chunk, draft or first output",
                )
                pending[j] -= need
                demand += need
            else:
                require(
                    prefill == 0 and draft <= cfg["mtp"] and 1 <= out <= 1 + draft,
                    "invalid decode or speculative width",
                )
                # New tokens depend on the previous decision. No next decode
                # can start before that request's previous step completes.
                require(start >= last[j], "decode before prior output")
                demand += 1 + draft
            if out:
                require(
                    emitted[j] < row["tokens"] and end <= row["visible_ns"][emitted[j]],
                    "token precedes scheduler step",
                )
            emitted[j] += out
            require(emitted[j] <= row["tokens"], "too many output tokens")
            if pending[j] == 0 and emitted[j] == row["tokens"]:
                if emitted[j]:
                    require(end <= row["last_ns"], "last token precedes scheduler step")
                del pending[j]
            last[j] = end
        require(demand <= cfg["max_num_batched_tokens"], "scheduler token budget exceeded")
    require(not pending, "missing input or decode steps")
    return assigned


def _simultaneous(physical):
    # Intersect the actual first-step interval unions. A PP bubble inside
    # a replica's min/max envelope is not active work on that replica.
    events = []
    for rank in physical:
        if rank["steps"]:
            first = rank["steps"][0]
            replica = rank["replica"]
            events.extend(((first["start_ns"], 1, replica), (first["end_ns"], -1, replica)))
    busy = {}
    count = len({r for _, _, r in events})
    for _, change, r in sorted(events):
        busy[r] = busy.get(r, 0) + change
        if not busy[r]:
            del busy[r]
        if len(busy) == count:
            return True
    return False


def verify(group, cfg, *, chunked, sample, activation, index):
    """Rows have already been checked against the exact ordered preflight IDs.

    Return the physical-to-logical mapping so the caller can pin it for the arm.
    The input is scheduler evidence from the owner, never inferred from TTFT.
    """
    event = group.get("execution")
    _fields(event, "schema sample_sha256 activation_sha256 group_index ranks")
    require(
        event["schema"] == SCHEMA
        and bound_sha(sample)
        and bound_sha(activation)
        and sample != activation
        and event["sample_sha256"] == sample
        and event["activation_sha256"] == activation
        and _int(event["group_index"])
        and event["group_index"] == index,
        "wrong rank execution binding",
    )
    shape = tuple(cfg[k] for k in ("dp", "pp", "tp"))
    require(
        type(chunked) is bool
        and all(_int(x, 1) for x in shape)
        and all(
            _int(cfg[k], 1)
            for k in ("batch", "max_num_seqs", "prefill_chunk", "max_num_batched_tokens")
        )
        and _int(cfg["mtp"])
        and cfg["prefix_cache"] == 0,
        "invalid execution config",
    )
    dp, pp, tp = shape
    physical = event["ranks"]
    require(type(physical) is list and len(physical) == dp * pp * tp, "incomplete rank set")
    coords = {}
    for number, rank in enumerate(physical):
        coord = _trace(rank, group, shape)
        require(
            _int(rank["rank"]) and rank["rank"] == number and coord not in coords,
            "duplicate, missing or unordered rank",
        )
        coords[coord] = rank
    rows = group["requests"]
    for row in rows:
        stamps = row.get("visible_ns")
        require(
            type(stamps) is list
            and len(stamps) == row["tokens"]
            and all(_int(x, 1) for x in stamps)
            and all(a <= b for a, b in zip(stamps, stamps[1:]))
            and (not stamps or (stamps[0] == row["first_ns"] and stamps[-1] == row["last_ns"])),
            "missing or altered token clocks",
        )
    first = min((r["first_ns"] if r["tokens"] else r["end_ns"]) for r in rows)
    covered = []
    for replica in range(dp):
        ranks = [[coords[replica, stage, lane] for lane in range(tp)] for stage in range(pp)]
        covered.extend(_replica(ranks, rows, cfg, chunked, first))
    require(sorted(covered) == list(range(len(rows))), "missing or duplicated DP assignment")
    # A buffered stream can hide replicas that ran end-to-end in sequence.
    # With synchronized worker clocks, require one common first-step window.
    require(_simultaneous(physical), "disjoint replica launches")
    return tuple(coords)
