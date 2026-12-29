"""Paired scheduler deltas after successful replay. Never infer speed or causality from a phase."""

from collections import Counter
import statistics

from switch_trial import require

_FOLLOW = {
    "prefill": ("prefill", "prefill_chunk", "max_num_batched_tokens"),
    "mixed": ("mixed", "max_num_batched_tokens", "max_num_seqs"),
    "decode": ("decode", "tp", "dp", "mtp"),
    "overlap": ("replica_overlap", "dp", "pp"),
    "gaps": ("dispatch_and_drain", "graph", "concurrency"),
}


def _partition(run):
    t = run["execution_timing"]
    require(
        t["status"] == "complete"
        and t["wall_ns"] == run["measured_ns"]
        and t["traced_groups"] == run["groups"],
        "partial rank clock",
    )
    out = {phase: row["exclusive_ns"] for phase, row in t["phases"].items()}
    out["overlap"] = t["phase_overlap_ns"]
    out["gaps"] = sum(t[k + "_gap_ns"] for k in ("leading", "internal", "trailing"))
    require(
        out.keys() == _FOLLOW.keys() and sum(out.values()) == t["wall_ns"],
        "unbalanced phase attribution",
    )
    return out


def _unique(values):
    top = max(values.values())
    keys = [key for key, v in values.items() if v == top]
    return keys[0] if top > 0 and len(keys) == 1 else None


def _majority(values):
    counts = Counter(values)
    return next((k for k, n in counts.items() if k and 2 * n > len(values)), None)


def compare(control, candidate, *, matched_outputs, primary):
    """Use ordered same-round pairs and keep warmups and padding out of advice."""
    pairs = []
    for base, new in zip(control["runs"], candidate["runs"]):
        a, b = _partition(base), _partition(new)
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
    require(
        len(pairs) == len(control["runs"]) == len(candidate["runs"]) >= 3,
        "incomplete measured pairs",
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
