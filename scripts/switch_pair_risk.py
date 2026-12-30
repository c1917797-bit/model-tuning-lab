"""Compare total completed work per unit time without discarding a slow paired repeat."""

from fractions import Fraction
from statistics import median

from switch_trial import require


def _positive(value):
    require(type(value) in (float, int, Fraction) and value > 0, "invalid paired work or time")
    return Fraction(str(value)) if type(value) is float else Fraction(value)


def _arm(samples):
    """The input unit is fixed per comparison, e.g. requests/ns, tokens/s."""
    values = [(_positive(work), _positive(span)) for work, span in samples]
    work = sum(w for w, _ in values)
    duration = sum(s for _, s in values)
    return (
        work / duration,
        [w / s for w, s in values],
        [(work - w) / (duration - s) for w, s in values],
    )


def compare(control, treatment, *, target=1, minimum_rate=None):
    """Return descriptive sensitivity plus exact comparisons of aggregate rates.

    Removing each pair in turn is purely diagnostic. All timed repeats count
    towards the decision. In particular we never drop the first pair.
    """
    require(3 <= len(control) == len(treatment) <= 10, "missing paired repeats")
    a, left, drop_left = _arm(control)
    b, right, drop_right = _arm(treatment)
    threshold = _positive(target)
    ratios = [y / x for x, y in zip(left, right)]
    omitted = [y / x for x, y in zip(drop_left, drop_right)]
    pooled = b / a
    slack = pooled - threshold
    absolute = None if minimum_rate is None else b / _positive(minimum_rate) - 1
    summary = dict(
        ratios=list(map(float, ratios)),
        worst_pair=ratios.index(min(ratios)),
        losses=[i for i, ratio in enumerate(ratios) if ratio < 1],
        median_ratio=float(median(right) / median(left)),
        pooled_ratio=float(pooled),
        leave_one_out=list(map(float, omitted)),
        sensitive_to_one_pair=min(omitted + [pooled]) < threshold <= max(omitted + [pooled]),
        relative_pass=slack >= 0,
        absolute_pass=None if absolute is None else absolute >= 0,
        throughput_margin=float(slack if absolute is None else min(slack, absolute)),
    )
    return summary, pooled


def _rate_panel(sides, limits, goal=None):
    # For verified, equal output counts the sum of spans is proportional
    # to the sum of reciprocal rates. Unequal work must use compare directly.
    def spans(arm):
        return [(1, 1 / _positive(rate)) for rate in sides[arm]]

    return compare(
        spans("control"),
        spans("treatment"),
        target=limits["throughput_ratio"],
        minimum_rate=goal["min_throughput_tps"] if goal else None,
    )


def _trace_rates(trace):
    require(
        len({r["tokens"] for arm in trace.values() for r in arm}) == 1,
        "unequal paired output work",
    )
    return {arm: [r["throughput_tps"] for r in trace[arm]] for arm in ("control", "treatment")}


def joint(cells, limits, goals=None, *, fixed=None, wall=None):
    """Keep class gates independent. For shared clocks only the wall defines total gain."""
    require(bool(cells) and ((fixed is None) != (wall is None)), "missing paired workload")
    if fixed is not None:
        require(len(fixed) == len(cells), "incomplete paired workloads")
    panels = []
    total = weight = 0
    for i, cell in enumerate(cells):
        sides = fixed[i] if fixed is not None else _trace_rates(cell["trace"])
        panel, ratio = _rate_panel(sides, limits, goals[i] if goals else None)
        panels.append(panel)
        w = _positive(cell["workload"]["weight"])
        total += w * (ratio - 1)
        weight += w
    gain = total / weight
    result = dict(cells=panels)
    if wall is not None:
        result["wall"], ratio = _rate_panel(_trace_rates(wall), limits)
        gain = ratio - 1
    all_panels = panels + ([result["wall"]] if wall is not None else [])
    result.update(
        gain=float(gain),
        relative_pass=all(p["relative_pass"] for p in all_panels),
        absolute_pass=None if goals is None else all(p["absolute_pass"] for p in panels),
        throughput_margin=min(p["throughput_margin"] for p in all_panels),
    )
    return result, gain


def constrain(score, report):
    """The tightest throughput slack drives GP feasibility. Preserve the median gain."""
    score["pooled"] = report
    score["relative_pass"] &= report["relative_pass"]
    if score["absolute_pass"] is not None:
        score["absolute_pass"] &= report["absolute_pass"]
    score["margins"][2] = min(score["margins"][2], report["throughput_margin"])


def rewrite(arms, control, candidate, same_tokenizer):
    """Counts and nanoseconds are integral. No ratios for unmatched tokenizers."""
    result = {}
    for key, count in (("requests_per_s", "requests"), ("tokens_per_s", "total_output_tokens")):
        sides = [
            [(r[count], r["measured_ns"]) for r in arms[name]["runs"]]
            for name in (control, candidate)
        ]
        if count == "total_output_tokens" and (
            not same_tokenizer or any(not work for side in sides for work, _ in side)
        ):
            result[key] = None
        else:
            result[key], _ = compare(*sides)
    return result
