"""Compare prospectively fixed and post-hoc positions on two paired CPU panels.

The caller supplies independently verified rounds of one schedule and workload.
A positional contrast can expose selection effects but cannot establish a cause.
"""

from fractions import Fraction
from statistics import median

from switch_step_noise import STEPS, _blocks
from switch_trial import require


def _anchors(prior, reference):
    # Even-sized integer medians would otherwise round through binary floats.
    medians = {
        step: median(Fraction(row["times"][reference][step]) for row in prior) for step in STEPS
    }
    peak = max(medians.values())
    return [step for step in STEPS if medians[step] == peak]


def _at(values, anchors):
    return Fraction(sum(values[step] for step in anchors), len(anchors))


def _pair(ref, candidate, anchors):
    peaks = [k for k in STEPS if ref[k] == ref["worst"]]
    # The first maximum in token order breaks any remaining ties.
    posthoc = max(peaks, key=candidate.__getitem__)
    fixed_ref = _at(ref, anchors)
    fixed_candidate = _at(candidate, anchors)
    delta = candidate["worst"] - ref["worst"]
    fixed = fixed_candidate - fixed_ref
    gap = candidate["worst"] - fixed_candidate
    base_gap = ref["worst"] - fixed_ref
    require(
        delta == fixed + gap - base_gap and min(gap, base_gap) >= 0,
        "invalid fixed peak decomposition",
    )
    return dict(
        mean_delta_ns=delta,
        mean_fixed_ns=fixed,
        candidate_gap_ns=gap,
        reference_gap_ns=base_gap,
        posthoc_ns=candidate[posthoc] - ref[posthoc],
        relocation_rate=int(candidate[posthoc] < candidate["worst"]),
        candidate_off_anchor_rate=int(all(candidate[k] < candidate["worst"] for k in anchors)),
        reference_off_anchor_rate=int(all(ref[k] < ref["worst"] for k in anchors)),
    )


def audit(prior, repeat, reference, arms):
    """Freeze first-round reference median peaks. Average repeats inside each block.

    Tied anchors share one vote. Relocation means that the second-round peak
    sets are disjoint. Off-anchor rates compare each set with the frozen set.
    Matching cuts across candidate repeats must be verified by the caller.
    """
    require(
        type(arms) is tuple
        and (
            (
                reference == "native"
                and arms in (("repeat",), ("patched",), ("placebo",), ("patched", "placebo"))
            )
            or (reference == "patched" and arms == ("placebo",))
        ),
        "unsupported anchor contrast",
    )
    anchors = _anchors(_blocks(prior), reference)
    blocks = _blocks(repeat)
    totals = {}
    for row in blocks:
        times = row["times"]
        contrasts = [_pair(times[reference], times[arm], anchors) for arm in arms]
        for name in contrasts[0]:
            total = sum(item[name] for item in contrasts)
            totals[name] = totals.get(name, 0) + Fraction(total, len(arms))
    require(
        totals["mean_delta_ns"]
        == totals["mean_fixed_ns"] + totals["candidate_gap_ns"] - totals["reference_gap_ns"],
        "inconsistent block-weighted peak decomposition",
    )
    return dict(
        anchors=anchors,
        blocks=len(blocks),
        reference=reference,
        arms=list(arms),
        **{name: float(value / len(blocks)) for name, value in totals.items()},
    )
