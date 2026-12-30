"""Paired latency diagnostics on the fixed 17-token CPU prefill experiment."""

from fractions import Fraction
from statistics import median

from switch_gdn_controls import ARMS, SQUARE
from switch_prefill_extend import schedules
from switch_trial import require

_METRICS = ("total_ns", "prefill_ns", "last_ns")
_TOTAL = Fraction(2, 100)
_LAST = Fraction(5, 100)


def _validate(rows, native, packed, previous):
    for cuts in (native, packed, previous):
        require(
            type(cuts) is list
            and 2 <= len(cuts) <= 17
            and all(type(n) is int and n > 0 for n in cuts)
            and sum(cuts) == 17
            and cuts[-1] == 1,
            "invalid 17-token prefill cuts",
        )
    limit = max(packed)
    require(
        schedules(limit) == (tuple(packed), tuple(native))
        and max(previous) <= limit
        and len(previous) == len(packed),
        "different prefill limit or call count",
    )
    require(type(rows) is list and len(rows) == 8, "expected eight paired blocks")
    seen = set()
    for row in rows:
        require(
            type(row) is dict and row.keys() == {"worker", "block", "order", "times"},
            "block fields",
        )
        worker, block = row["worker"], row["block"]
        require(
            type(worker) is int
            and worker in (0, 1)
            and type(block) is int
            and block in range(4)
            and (worker, block) not in seen,
            "invalid or duplicate worker block",
        )
        seen.add((worker, block))
        expected = [ARMS[i] for i in SQUARE[(worker + block) % 4]]
        times = row["times"]
        require(row["order"] == expected, "different prefill arm order")
        require(type(times) is dict and times.keys() == set(ARMS), "incomplete prefill arms")
        for t in times.values():
            require(
                type(t) is dict
                and t.keys() == set(_METRICS)
                and all(type(x) is int and 0 < x < 2**63 for x in t.values())
                and t["total_ns"] == t["prefill_ns"] + t["last_ns"],
                "inconsistent prefill clock",
            )


def _metric(rows, reference, candidates, key):
    # Positive means faster. A repeated schedule contributes one mean time per
    # block, not two votes. For the order check each actual exposure has its
    # own position relative to the reference, even if the two straddle it.
    by_order = {True: [], False: []}
    workers = {"0": [], "1": []}
    changes = []
    for row in rows:
        times, order = row["times"], row["order"]
        base = times[reference][key]
        pair = []
        for arm in candidates:
            drop = Fraction(base - times[arm][key], base)
            pair.append(drop)
            by_order[order.index(reference) < order.index(arm)].append(drop)
        change = sum(pair) / len(pair)
        workers[str(row["worker"])].append(change)
        changes.append(change)
    center = median(changes)
    wins = sum(d > 0 for d in changes)
    return dict(
        median_drop=center,
        mad=median(abs(d - center) for d in changes),
        wins=wins,
        losses=sum(d < 0 for d in changes),
        win_rate=wins / len(changes),
        by_worker={k: float(median(v)) for k, v in workers.items()},
        reference_first=float(median(by_order[True])),
        candidate_first=float(median(by_order[False])),
    )


def _consistent(metric, floor, *, slower=False):
    sign = -1 if slower else 1
    return (
        metric["losses" if slower else "wins"] >= 6
        and sign * metric["median_drop"] > floor
        and sign * metric["reference_first"] > 0
        and sign * metric["candidate_first"] > 0
        and all(sign * x > 0 for x in metric["by_worker"].values())
    )


def _comparison(rows, null, *candidates, reference="native"):
    data = {k: _metric(rows, reference, candidates, k) for k in _METRICS}
    if null is None:
        return data

    def threshold(key, minimum):
        aa = null[key]
        return max(minimum, data[key]["mad"], abs(aa["median_drop"]), aa["mad"])

    total = threshold("total_ns", _TOTAL)
    last = threshold("last_ns", _LAST)
    faster = _consistent(data["total_ns"], total)
    regression = _consistent(data["last_ns"], last, slower=True)
    return dict(
        data,
        passed=faster and not regression,
        reason="last_regression"
        if regression
        else "total_improved"
        if faster
        else "insufficient_total",
        total_floor=float(total),
        last_floor=float(last),
        last_regression=regression,
    )


def decide(rows, native, packed, previous):
    """Assess one pre-validated batch/limit. Never pool different width or limit strata."""
    _validate(rows, native, packed, previous)
    null = _comparison(rows, None, "repeat")
    audit = dict(
        native_repeat=null,
        patched=_comparison(rows, null, "patched"),
        placebo=_comparison(rows, null, "placebo"),
        combined=None,
        packed_vs_previous=None,
    )
    arm, reason = "native", "no_supported_improvement"
    if packed == previous:
        both = audit["combined"] = _comparison(rows, null, "patched", "placebo")
        if packed == native:
            reason = "same_native_schedule"
        elif both["passed"]:
            arm, reason = "patched", "combined_improvement"
        else:
            reason = both["reason"]
    else:
        direct = audit["packed_vs_previous"] = _comparison(
            rows, null, "patched", reference="placebo"
        )
        if audit["placebo"]["passed"]:
            if audit["patched"]["passed"] and direct["passed"]:
                arm, reason = "patched", "direct_improvement"
            else:
                arm, reason = "placebo", "keep_previous"
        elif audit["patched"]["passed"]:
            arm, reason = "patched", "only_packed_supported"

    # Use exact ratios through the strict comparisons, then serialize as JSON numbers.
    for view in audit.values():
        if view:
            for key in _METRICS:
                for field in ("median_drop", "mad"):
                    view[key][field] = float(view[key][field])
    return dict(
        action="retain_native" if arm == "native" else "review_patch",
        cuts=list({"native": native, "patched": packed, "placebo": previous}[arm]),
        selected_arm=arm,
        reason=reason,
        audit=audit,
        scope="tiny_qwen3_next_cpu",
        deployment_permitted=False,
        service_evidence=False,
        device_requested=False,
    )
