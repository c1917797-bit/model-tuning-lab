"""Measure synchronized steps on a verified clock. Never infer a causal path from a late Rank."""

from collections import Counter
from itertools import zip_longest
import json

import switch_profile as profile
import switch_profile_chunks as chunks


SCHEMA = "switch-profile-sync/v1"
CHUNK_SCHEMA = "switch-profile-sync/v2"
_TIMES = (
    "wall_ns",
    "start_skew_ns",
    "tp_tail_ns",
    "dp_tail_ns",
    "unknown_ns",
    "mixed_ns",
    "overlap_ns",
)


def _check(ok):
    if not ok:
        raise ValueError("inconsistent synchronized profiling steps")


def _integer(x, minimum=0):
    return type(x) is int and minimum <= x < 2**63


def _groups(lengths, dp):
    _check(_integer(dp, 1) and dp <= 64)
    _check(isinstance(lengths, (tuple, list)) and lengths and all(_integer(n, 2) for n in lengths))
    # Assign in scheduler order first. Sorting within replicas compares shapes
    # independently of the order in which the requests entered that replica.
    return [sorted(lengths[i::dp], reverse=True) for i in range(dp)]


def length_skew(lengths, dp, phase):
    """Compare round-robin shape envelopes, not durations or expected gains."""
    _check(phase in ("prefill", "decode"))
    groups = _groups(lengths, dp)
    lower = upper = 0
    for row in zip_longest(*groups, fillvalue=0):
        lo, hi = min(row), max(row)
        lower += lo * lo if phase == "prefill" else lo
        upper += hi * hi if phase == "prefill" else hi
    # Equal multisets give zero, an idle replica gives one. Eligibility for
    # an actual capture still requires a nonempty workload on every replica.
    return (upper - lower) / (upper + lower)


def _topology(tp, dp, lengths, layout):
    _check(_integer(tp, 1) and _integer(dp, 1) and tp * dp <= 64)
    if layout is not None:
        cfg = layout["settings"]
        _check(
            cfg["tp"] == tp
            and cfg["dp"] == dp
            and cfg["pp"] == 1
            and not cfg["mtp"]
            and not cfg["prefix_cache"]
            and lengths == [p["tokens"] for p in layout["prompts"]]
        )
    _check(type(lengths) is list and len(lengths) >= dp)
    groups = _groups(lengths, dp)
    # Sum of squared input lengths is a shape proxy for prefill attention.
    # It is never a measured kernel duration or an assumed per-token cost.
    return (
        [sum(group) for group in groups],
        [len(group) for group in groups],
        [sum(n * n for n in group) for group in groups],
        any(group != groups[0] for group in groups[1:]),
    )


def _phases(phases):
    selection = {phases} if isinstance(phases, str) else set(phases)
    _check(selection and selection <= {"prefill", "mixed", "decode"})
    return selection


def _chunk_work(lengths, dp, plan, step):
    # One ordered row per logical request. TP lanes observe identical work.
    frame = chunks.frame(lengths, plan, step)
    groups = [frame[i::dp] for i in range(dp)]
    shapes = [sorted(tuple(r[:3]) for r in group) for group in groups]
    return dict(
        frame=frame,
        replica_tokens=[sum(r[1] for r in group) for group in groups],
        replica_requests=list(map(len, groups)),
        replica_prefill_tokens=[sum(r[2] for r in group) for group in groups],
        replica_decode_tokens=[sum(r[1] - r[2] for r in group) for group in groups],
        # Incremental shape proxy. Summed over the prompt it recovers L².
        replica_prompt_work=[
            sum(n * (2 * computed + n) for computed, _, n, _ in group) for group in groups
        ],
        # Prefill includes this chunk. Decode sees only the already computed
        # prefix, including any decode steps executed during mixed windows.
        replica_context_tokens=[
            sum(computed + n for computed, _, n, _ in group) for group in groups
        ],
    ), any(s != shapes[0] for s in shapes[1:])


def _work(topology, phase, decodes, lengths, plan, step):
    if plan:
        _check(phase == chunks.phase(plan, step))
        return _chunk_work(lengths, len(topology[0]), plan, step)
    _check(phase in ("prefill", "decode"))
    prefill, requests, squares, distinct_shapes = topology
    return dict(
        replica_tokens=list(prefill if phase == "prefill" else requests),
        replica_requests=list(requests),
        replica_prompt_work=list(squares),
        replica_context_tokens=[n + q * decodes for n, q in zip(prefill, requests)],
    ), distinct_shapes


def check_replica_skew(tp, dp, rows):
    """Only for a failed frame. A common instant per TP group does not prove global overlap."""
    _check(_integer(tp, 1) and _integer(dp, 2) and len(rows) == tp * dp <= 64)
    starts = [row["start_ns"] for row in rows]
    ends = [row["end_ns"] for row in rows]
    _check(all(_integer(t) for t in starts + ends) and max(starts) >= min(ends))
    for i in range(0, len(rows), tp):
        _check(max(starts[i : i + tp]) < min(ends[i : i + tp]))


def _geometry(tp, dp, starts, ends, work):
    fields, distinct_shapes = work
    loads, contexts = fields["replica_tokens"], fields["replica_context_tokens"]
    _check(len(starts) == len(ends) == tp * dp and len(loads) == len(contexts) == dp)
    _check(all(_integer(t) for t in starts + ends) and min(starts) == 0 and max(starts) < min(ends))
    _check(all(_integer(t, 1) for t in loads + contexts))
    maxima = []
    ranks = []
    spreads = []
    for base in range(0, len(ends), tp):
        group = ends[base : base + tp]
        last = max(group)
        maxima.append(last)
        spreads.append(last - min(group))
        ranks.append([base + i for i, t in enumerate(group) if t == last])
    wall = max(maxima)
    replicas = [i for i, t in enumerate(maxima) if t == wall]
    spread = wall - min(maxima)
    return dict(
        rank_starts_ns=starts,
        rank_ends_ns=ends,
        wall_ns=wall,
        start_skew_ns=max(starts),
        tp_tail_ns=max(spreads),
        dp_tail_ns=spread,
        tail_ranks=[r for i in replicas for r in ranks[i]],
        tail_replicas=replicas,
        tp_tail_ranks=ranks,
        tokens=sum(loads),
        **fields,
        token_spread=max(loads) - min(loads),
        load_confounded=spread > 0 and distinct_shapes,
    )


def _segments(events, windows):
    """Stream ordered tasks once per Rank, retaining tasks spanning step boundaries."""
    it = iter(events)
    event = next(it, None)
    carry = []
    for lo, hi in windows:
        while event is not None and event[0] < hi:
            a, b, family, _ = event
            if b > lo:
                carry.append((a, b, profile.KINDS.get(family, "unknown")))
            event = next(it, None)
        yield [(max(a, lo), min(b, hi), key) for a, b, key in carry if b > lo]
        carry = [task for task in carry if task[1] > hi]


def _exposure(row, tasks):
    """Tied finishers must agree at the same instant, including observed idle time."""
    late = row["tail_ranks"]
    markers = []
    active = {}
    # A worker has no attributable time before its own window opens.
    for rank in late:
        active[rank] = Counter(unknown=1)
        markers.append((row["rank_starts_ns"][rank], rank, "unknown", -1))
        for a, b, key in tasks[rank]:
            markers.extend(((a, rank, key, 1), (b, rank, key, -1)))

    def state(worker):
        if not worker:
            return "gap"
        return next(iter(worker)) if len(worker) == 1 else "mixed"

    def overlap(worker):
        return "communication" in worker and "compute" in worker

    votes = Counter(unknown=len(late))
    duration = Counter()
    common = 0
    prev = 0
    markers.append((row["wall_ns"], -1, "", 0))
    for at, rank, key, delta in sorted(markers):
        if at > prev:
            label = next(iter(votes)) if len(votes) == 1 else "unknown"
            duration[label] += at - prev
            if common == len(late):
                duration["overlap"] += at - prev
            prev = at
        if not delta:
            continue
        worker = active[rank]
        old = state(worker)
        common -= overlap(worker)
        worker[key] += delta
        if worker[key] == 0:
            del worker[key]
        common += overlap(worker)
        votes[old] -= 1
        if votes[old] == 0:
            del votes[old]
        votes[state(worker)] += 1
    return dict(
        exclusive_ns={k: duration[k] for k in profile.FEATURES},
        unknown_ns=duration["unknown"],
        mixed_ns=duration["mixed"],
        overlap_ns=duration["overlap"],
    )


def _summary(tp, dp, steps, lengths, plan, decode_steps):
    totals = {k: sum(row[k] for row in steps) for k in _TIMES}
    span = totals["wall_ns"]
    amounts = {k: sum(row["exclusive_ns"][k] for row in steps) for k in profile.FEATURES}
    leader = profile._leader(
        [dict(amounts, span=span, unknown=totals["unknown_ns"], overlap=totals["mixed_ns"])]
    )
    return dict(
        schema=CHUNK_SCHEMA if plan else SCHEMA,
        **(dict(chunks=plan, decode_steps=decode_steps) if plan else {}),
        tp=tp,
        dp=dp,
        prompt_lengths=lengths,
        steps=steps,
        **totals,
        features={k: n / span for k, n in amounts.items()},
        unknown_fraction=totals["unknown_ns"] / span,
        load_confounded_ns=sum(r["dp_tail_ns"] for r in steps if r["load_confounded"]),
        dominant=leader,
    )


def _schedule(plan, decode_steps, selected):
    _check(_integer(decode_steps, 2) and decode_steps <= 128)
    start = plan["warmup"]
    return [
        i
        for i in range(start, start + plan["passes"] + decode_steps)
        if chunks.phase(plan, i) in selected
    ]


def summarize(timelines, bounds, layout, phases):
    """Use only the synchronized receipt's ordered, already verified DP partition."""
    selection = _phases(phases)
    tp, dp = layout["settings"]["tp"], layout["settings"]["dp"]
    lengths = [p["tokens"] for p in layout["prompts"]]
    topology = _topology(tp, dp, lengths, layout)
    plan = chunks.build(lengths, layout["settings"])
    ranks = range(tp * dp)
    _check(set(timelines) == set(bounds) == set(ranks))
    index = sorted(bounds[0])
    _check(
        index
        and all(_integer(i) for i in index)
        and all(sorted(b) == index for b in bounds.values())
    )
    if plan:
        full = _schedule(plan, len(index) - plan["passes"], {"prefill", "mixed", "decode"})
        _check(index == full)
    steps = []
    previously = None
    count = 0
    for step in index:
        windows = [bounds[r][step] for r in ranks]
        phase, tokens = windows[0][2:]
        _check(all(w[2:] == windows[0][2:] for w in windows))
        work = _work(topology, phase, count, lengths, plan, step)
        loads = work[0]["replica_tokens"]
        _check(_integer(tokens, 1) and tokens == sum(loads))
        origin = min(w[0] for w in windows)
        _check(_integer(origin) and (previously is None or previously <= origin))
        starts = [w[0] - origin for w in windows]
        ends = [w[1] - origin for w in windows]
        if phase in selection:
            if not steps:
                epoch = origin
            steps.append(
                dict(
                    step=step,
                    phase=phase,
                    offset_ns=origin - epoch,
                    **_geometry(tp, dp, starts, ends, work),
                )
            )
        count += phase == "decode"
        previously = origin + max(ends)
    _check({r["phase"] for r in steps} == selection)

    streams = [
        _segments(timelines[rank], [bounds[rank][r["step"]][:2] for r in steps]) for rank in ranks
    ]
    for row in steps:
        base = epoch + row["offset_ns"]
        tasks = {}
        for rank, stream in enumerate(streams):
            segments = next(stream)
            _check(segments)
            if rank in row["tail_ranks"]:
                tasks[rank] = [(a - base, b - base, key) for a, b, key in segments]
        row.update(_exposure(row, tasks))
    return validate(_summary(tp, dp, steps, lengths, plan, count), layout=layout, phases=selection)


def validate(summary, *, layout=None, phases=None):
    """Replay geometry and exact totals. Raw task replay remains the collector's job."""
    try:
        tp, dp = summary["tp"], summary["dp"]
        lengths = summary["prompt_lengths"]
        topology = _topology(tp, dp, lengths, layout)
        rows = summary["steps"]
        limit = chunks.MAX_PASSES + 128 if "chunks" in summary else 144
        _check(type(rows) is list and 0 < len(rows) <= limit)
        selected = _phases(row["phase"] for row in rows)
        _check(phases is None or selected == _phases(phases))
        plan = summary.get("chunks")
        decode_steps = summary.get("decode_steps")
        if layout is not None:
            _check(plan == chunks.build(lengths, layout["settings"]))
        if plan is not None:
            _check(len(lengths) <= 16)
            plan = chunks.derive(lengths, plan["chunk"])
            _check(plan and [r["step"] for r in rows] == _schedule(plan, decode_steps, selected))
        previous = last_end = decodes = 0
        rebuilt = []
        for row in rows:
            step, phase, offset = row["step"], row["phase"], row["offset_ns"]
            _check(_integer(step) and (not rebuilt or step == previous + 1))
            _check(_integer(offset) and (offset >= last_end if rebuilt else offset == 0))
            _check(phase == "decode" or decodes == 0)
            work = _work(topology, phase, decodes, lengths, plan, step)
            geometry = _geometry(tp, dp, row["rank_starts_ns"], row["rank_ends_ns"], work)
            exclusive = row["exclusive_ns"]
            unknown, mixed, overlap = row["unknown_ns"], row["mixed_ns"], row["overlap_ns"]
            _check(
                set(exclusive) == set(profile.FEATURES)
                and all(_integer(n) for n in [unknown, mixed, overlap, *exclusive.values()])
            )
            _check(
                overlap <= mixed
                and sum(exclusive.values()) + unknown + mixed == geometry["wall_ns"]
            )
            _check(unknown >= max(geometry["rank_starts_ns"][r] for r in geometry["tail_ranks"]))
            rebuilt.append(
                dict(
                    step=step,
                    phase=phase,
                    offset_ns=offset,
                    **geometry,
                    exclusive_ns=exclusive,
                    unknown_ns=unknown,
                    mixed_ns=mixed,
                    overlap_ns=overlap,
                )
            )
            previous = step
            last_end = offset + geometry["wall_ns"]
            decodes += phase == "decode"
        expected = _summary(tp, dp, rebuilt, lengths, plan, decode_steps)
        _check(
            json.dumps(summary, sort_keys=True, allow_nan=False)
            == json.dumps(expected, sort_keys=True, allow_nan=False)
        )
    except (TypeError, KeyError, IndexError, AttributeError, ArithmeticError) as exc:
        raise ValueError("invalid synchronized profiling summary") from exc
    return summary
