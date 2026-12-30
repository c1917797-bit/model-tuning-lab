"""Scheduler-clock diagnostics for verified fixed batches, without kernel or CPU attribution."""

from collections import defaultdict

from switch_trial import require


SCHEMA = "switch-rewrite-timing/v2"
_PHASES = ("prefill", "decode", "mixed")
_TOTALS = ("groups", "traced_groups", "wall_ns", "traced_wall_ns")
_WALL = (
    "active_union_ns",
    "phase_overlap_ns",
    "leading_gap_ns",
    "trailing_gap_ns",
    "internal_gap_ns",
)
_TOKENS = (
    "prefill_tokens",
    "draft_tokens",
    "committed_tokens",
    "first_output_tokens",
    "decode_committed_tokens",
    "decode_scheduled_tokens",
    "continued_prefill_tokens",
)
_WORK = (
    "steps",
    *_TOKENS,
    "exposure_upper_ns",
    "exclusive_ns",
    "tp_comparisons",
)
_TAIL = ("tp_tail_upper_ns", "tp_solo_tail_ns")
_SKEW = ("max_start_skew_ns", "max_finish_skew_ns", "max_duration_skew_ns")


def _new():
    return dict(
        schema=SCHEMA,
        **dict.fromkeys((*_TOTALS, *_WALL, *_TAIL), 0),
        phases={
            k: dict(**dict.fromkeys((*_WORK, *_TAIL, *_SKEW), 0), worst_tail=None) for k in _PHASES
        },
    )


def _finish(out):
    seen = out["traced_groups"]
    if not seen:
        out.update(status="unavailable", phases=None, **dict.fromkeys((*_WALL, *_TAIL)))
        return out
    out["status"] = "complete" if seen == out["groups"] else "partial"
    if not any(row["tp_comparisons"] for row in out["phases"].values()):
        out.update(dict.fromkeys(_TAIL))
    for row in out["phases"].values():
        if not row["tp_comparisons"]:
            row.update(dict.fromkeys((*_TAIL, *_SKEW)))
    return out


def _worst(row, candidate):
    if candidate is None:
        return
    old = row["worst_tail"]
    if not old or (candidate["tail_ns"], -candidate["rank"]) > (old["tail_ns"], -old["rank"]):
        row["worst_tail"] = dict(candidate)


def _tp(phase, row, lanes, index, events):
    """Compare only lanes executing the very same replica/stage/step."""
    if len(lanes) < 2:
        return
    row["tp_comparisons"] += 1
    steps = [r["steps"][index] for r in lanes]
    starts = [s["start_ns"] for s in steps]
    ends = [s["end_ns"] for s in steps]
    durations = [b - a for a, b in zip(starts, ends)]
    for key, values in zip(_SKEW, (starts, ends, durations)):
        row[key] = max(row[key], max(values) - min(values))
    # A skew can include idle time or delayed launch. Only the unique last
    # lane's own activity after its last peer finishes is a tail candidate.
    runner_up, end = sorted(ends)[-2:]
    if runner_up == end:
        return
    i = ends.index(end)
    start = max(runner_up, starts[i])
    events.extend(((start, phase, 0, 1), (end, phase, 0, -1)))
    coord = {k: lanes[i][k] for k in ("rank", "replica", "stage", "lane")}
    _worst(row, dict(**coord, tail_ns=end - start))


def _nat(x):
    return type(x) is int and 0 <= x < 2**63


def _count_tokens(row, batch, emitted):
    """Track first outputs per logical slot while keeping a mixed window indivisible."""
    require(len({s[0] for s in batch}) == len(batch), "duplicate timing slot")
    for slot, inputs, drafts, commits in batch:
        if inputs:
            # Even the final prompt chunk has no drafts. It can finish without
            # a visible output, so count actual commits rather than completions.
            require(
                not emitted.get(slot) and not drafts and commits <= 1,
                "invalid timing prefill",
            )
            if slot in emitted:
                row["continued_prefill_tokens"] += inputs
            emitted[slot] = bool(commits)
            row["prefill_tokens"] += inputs
            row["first_output_tokens"] += commits
        else:
            require(emitted.get(slot) and 1 <= commits <= 1 + drafts, "invalid timing decode")
            row["draft_tokens"] += drafts
            row["decode_scheduled_tokens"] += 1 + drafts
            row["decode_committed_tokens"] += commits
        row["committed_tokens"] += commits


def _events(ranks, start, ends, phases):
    replicas = defaultdict(lambda: defaultdict(list))
    numbers, coords = set(), set()
    for r in ranks:
        point = tuple(r[k] for k in ("replica", "stage", "lane"))
        require(
            all(map(_nat, (*point, r["rank"])))
            and point not in coords
            and r["rank"] not in numbers,
            "invalid or repeated rank",
        )
        coords.add(point)
        numbers.add(r["rank"])
        replicas[r["replica"]][r["stage"]].append(r)
        prev = start
        for step in r["steps"]:
            a, b = step["start_ns"], step["end_ns"]
            require(_nat(a) and _nat(b) and prev <= a < b, "invalid rank window")
            prev = b

    events = []
    for stages in replicas.values():
        # A logical step contributes tokens once, irrespective of PP and TP.
        logical = next(iter(stages.values()))[0]["steps"]
        slots = [s["slots"] for s in logical]
        for lanes in stages.values():
            require(
                all([s["slots"] for s in r["steps"]] == slots for r in lanes),
                "inconsistent replica steps",
            )
        emitted = {}
        for i, batch in enumerate(slots):
            require(
                batch
                and all(len(s) == 4 and all(map(_nat, s)) and s[0] < len(ends) for s in batch),
                "invalid timing slots",
            )
            prefill = sum(s[1] > 0 for s in batch)
            phase = "prefill" if prefill == len(batch) else ("mixed" if prefill else "decode")
            row = phases[phase]
            row["steps"] += 1
            _count_tokens(row, batch, emitted)
            latest = min(ends[s[0]] for s in batch)
            for lanes in stages.values():
                for r in lanes:
                    step = r["steps"][i]
                    a, b = step["start_ns"], step["end_ns"]
                    require(b <= latest, "rank work after slot completion")
                    events.extend(((a, phase, 1, 0), (b, phase, -1, 0)))
                _tp(phase, row, lanes, i, events)
    require(events, "no active rank")
    return events


def _sweep(out, events, start, end):
    """One global half-open sweep. DP, PP and TP participants share this wall clock."""
    events.sort()
    active, tails = dict.fromkeys(_PHASES, 0), dict.fromkeys(_PHASES, 0)
    prev = events[0][0]
    out["leading_gap_ns"] = prev - start
    out["trailing_gap_ns"] = end - events[-1][0]
    for t, phase, delta, tail in events:
        span = t - prev
        if span:
            count = sum(active.values())
            concurrent = sum(x > 0 for x in active.values())
            if not count:
                out["internal_gap_ns"] += span
            else:
                out["active_union_ns"] += span
                if concurrent > 1:
                    out["phase_overlap_ns"] += span
                if any(tails.values()):
                    out["tp_tail_upper_ns"] += span
                    if count == 1:
                        out["tp_solo_tail_ns"] += span
                for k, row in out["phases"].items():
                    if active[k]:
                        row["exposure_upper_ns"] += span
                        if concurrent == 1:
                            row["exclusive_ns"] += span
                    if tails[k]:
                        row["tp_tail_upper_ns"] += span
                        if count == 1:
                            row["tp_solo_tail_ns"] += span
        active[phase] += delta
        tails[phase] += tail
        prev = t


def analyze(group):
    """Call after switch_rewrite_execution.verify. A legacy batch has no rank attribution."""
    start = group["start_ns"]
    ends = [r["end_ns"] for r in group["requests"]]
    require(
        _nat(start) and ends and all(_nat(t) and t > start for t in ends), "invalid batch window"
    )
    out = _new()
    out.update(groups=1, wall_ns=max(ends) - start)
    if "execution" not in group:
        return _finish(out)
    trace = group["execution"]
    require(
        isinstance(trace, dict) and isinstance(trace.get("ranks"), list), "invalid rank evidence"
    )
    events = _events(trace["ranks"], start, ends, out["phases"])
    out.update(traced_groups=1, traced_wall_ns=out["wall_ns"])
    _sweep(out, events, start, max(ends))
    return _finish(out)


def _check_tokens(phase, row):
    require(
        type(row) is dict and all(_nat(row.get(k)) for k in ("steps", *_TOKENS)),
        "missing or invalid timing tokens",
    )
    steps = row["steps"]
    inputs = row["prefill_tokens"]
    first = row["first_output_tokens"]
    decode = row["decode_committed_tokens"]
    scheduled = row["decode_scheduled_tokens"]
    # Each live decode slot schedules one base token in addition to its drafts.
    base = scheduled - row["draft_tokens"]
    require(
        row["committed_tokens"] == first + decode
        and max(first, row["continued_prefill_tokens"]) <= inputs
        and 0 <= base <= decode <= scheduled
        and (inputs >= steps if steps and phase != "decode" else not inputs)
        and (base >= steps if steps and phase != "prefill" else not scheduled),
        "inconsistent timing tokens",
    )


def empty_work():
    return {name: dict.fromkeys(("steps", *_TOKENS), 0) for name in _PHASES}


def logical_work(phases):
    """Project logical scheduler counts without attaching wall time to any token."""
    keys = ("steps", *_TOKENS)
    require(type(phases) is dict and phases.keys() == set(_PHASES), "incomplete timing phases")
    for name, row in phases.items():
        _check_tokens(name, row)
    return {name: {k: phases[name][k] for k in keys} for name in _PHASES}


def aggregate(reports):
    """Combine one arm's batches. Recompute v1 from verified steps before aggregating."""
    out = _new()
    for report in reports:
        require(report.get("schema") == out["schema"], "unexpected timing schema")
        for key in _TOTALS:
            out[key] += report[key]
        if not report["traced_groups"]:
            continue
        for key in (*_WALL, *_TAIL):
            out[key] += report[key] or 0
        for phase, row in out["phases"].items():
            source = report["phases"][phase]
            _check_tokens(phase, source)
            for key in (*_WORK, *_TAIL):
                row[key] += source[key] or 0
            for key in _SKEW:
                row[key] = max(row[key], source[key] or 0)
            _worst(row, source["worst_tail"])
    return _finish(out)
