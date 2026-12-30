"""Paired scheduler deltas after successful replay. Never infer speed or causality from a phase."""

from collections import Counter
import statistics

import switch_rewrite_timing as timing
from switch_trial import require

_LEGACY = "switch-rewrite-timing/v1"
_FOLLOW = {
    "prefill": ("prefill", "prefill_chunk", "max_num_batched_tokens"),
    "mixed": ("mixed", "max_num_batched_tokens", "max_num_seqs"),
    "decode": ("decode", "tp", "dp", "mtp"),
    "overlap": ("replica_overlap", "dp", "pp"),
    "gaps": ("dispatch_and_drain", "graph", "concurrency"),
}


def _partition(run, schema, groups):
    t = run["execution_timing"]
    require(
        t.get("schema") == schema in (_LEGACY, timing.SCHEMA),
        "different or missing timing schema",
    )
    phases = t.get("phases")
    counts = (t.get("groups"), t.get("traced_groups"), run.get("groups"))
    clocks = (t.get("traced_wall_ns"), t.get("wall_ns"), run.get("measured_ns"))
    require(
        t.get("status") == "complete"
        and all(type(n) is int and n > 0 for n in (*counts, *clocks))
        and counts == (groups,) * 3
        and len(set(clocks)) == 1
        and type(phases) is dict
        and phases.keys() == {"prefill", "mixed", "decode"}
        and all(type(row) is dict for row in phases.values()),
        "partial rank clock",
    )
    if schema == timing.SCHEMA:
        for phase, row in phases.items():
            timing._check_tokens(phase, row)
    out = {phase: row.get("exclusive_ns") for phase, row in phases.items()}
    out["overlap"] = t.get("phase_overlap_ns")
    gaps = [t.get(k + "_gap_ns") for k in ("leading", "internal", "trailing")]
    tail = t.get("tp_solo_tail_ns")
    require(
        all(type(n) is int and n >= 0 for n in (*out.values(), *gaps))
        and type(t.get("active_union_ns")) is int
        and sum(out.values()) == t.get("active_union_ns")
        and sum(out.values()) + sum(gaps) == t["wall_ns"]
        and "tp_solo_tail_ns" in t
        and (tail is None or type(tail) is int and 0 <= tail <= t["active_union_ns"]),
        "unbalanced phase attribution",
    )
    out["gaps"] = sum(gaps)
    return out


def _unique(values):
    top = max(values.values())
    keys = [key for key, v in values.items() if v == top]
    return keys[0] if top > 0 and len(keys) == 1 else None


def _majority(values):
    counts = Counter(values)
    return next((k for k, n in counts.items() if k and 2 * n > len(values)), None)


def _refine(hint, pairs, runs, focus, regression):
    """Only refine a wall-clock winner. Never split a mixed interval by token counts."""
    key = "largest_increase" if regression else "candidate"
    rows = [
        run["execution_timing"]["phases"][focus]
        for pair, run in zip(pairs, runs)
        if pair[key] == focus
    ]
    continued = sum(row["continued_prefill_tokens"] > 0 for row in rows)
    unused = sum(row["decode_scheduled_tokens"] > row["decode_committed_tokens"] for row in rows)
    hint["scheduler_review"] = dict(
        measured_rounds=len(pairs),
        focused_rounds=len(rows),
        continued_prefill_rounds=continued,
        uncommitted_draft_rounds=unused,
    )
    # A majority of all measured pairs must exhibit the signal in that same
    # phase. A few draft-heavy rounds or chunks in another phase cannot vote.
    axes = [k for k in hint["review_axes"] if k not in ("prefill_chunk", "mtp")]
    first = []
    if 2 * continued > len(pairs):
        first.append("prefill_chunk")
    if 2 * unused > len(pairs):
        first.append("mtp")
    hint["review_axes"] = first + axes


def compare(control, candidate, *, matched_outputs, primary):
    """Use ordered same-round pairs and keep warmups and padding out of advice."""
    require(
        all(
            type(a) is dict and isinstance(a.get("runs"), (list, tuple))
            for a in (control, candidate)
        )
        and len(control["runs"]) == len(candidate["runs"]) >= 3
        and all(
            type(r) is dict and type(r.get("execution_timing")) is dict
            for arm in (control, candidate)
            for r in arm["runs"]
        ),
        "incomplete measured pairs",
    )
    first = control["runs"][0]
    schema = first["execution_timing"].get("schema")
    groups = first.get("groups")
    pairs = []
    for base, new in zip(control["runs"], candidate["runs"]):
        a, b = (_partition(run, schema, groups) for run in (base, new))
        change = {k: b[k] - a[k] for k in a}
        delta = new["measured_ns"] - base["measured_ns"]
        require(sum(change.values()) == delta, "lost wall time in paired comparison")
        tails = [r["execution_timing"]["tp_solo_tail_ns"] for r in (base, new)]
        pairs.append(
            dict(
                control=_unique(a),
                candidate=_unique(b),
                delta_ns=delta,
                parts_delta_ns=change,
                largest_increase=_unique(change),
                solo_tp_tail_delta_ns=None if None in tails else tails[1] - tails[0],
            )
        )
    dominant = _majority([p["candidate"] for p in pairs])
    original = _majority([p["control"] for p in pairs])
    worse = _majority([p["largest_increase"] for p in pairs])
    median = statistics.median(p["delta_ns"] for p in pairs)
    # A growing slice can still sit on a faster total. Do not prescribe
    # a regression remedy when there is no typical wall-time regression.
    focus = worse if median > 0 else dominant
    hint = None
    if primary and matched_outputs and focus:
        phase, *axes = _FOLLOW[focus]
        hint = dict(
            observe=phase,
            review_axes=axes,
            reason="increased_wall_time" if median > 0 else "remaining_exposure",
        )
        if schema == timing.SCHEMA and focus in ("mixed", "prefill", "decode"):
            _refine(hint, pairs, candidate["runs"], focus, median > 0)
    return dict(
        pairs=pairs,
        median_delta_ns=median,
        control_dominant=original,
        candidate_dominant=dominant,
        dominant_changed=(original != dominant if original and dominant else None),
        largest_increase=worse,
        reprofile=hint,
        automatic_change=False,
        causal_claim=False,
    )
