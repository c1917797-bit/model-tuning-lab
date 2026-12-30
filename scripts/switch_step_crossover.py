"""Descriptive decomposition of the slowest step in paired tiny CPU traces.

A peak can change position even if all eight steps get faster. Attribute the
difference at a native peak first, then the nonnegative gap to the candidate
peak. This identity says nothing about an underlying cause or a pass threshold.
"""

from fractions import Fraction

from switch_gdn_controls import ARMS, SQUARE
from switch_trial import require


STEPS = tuple(f"step{i}" for i in range(1, 9))


def _validate(rows, arms):
    require(
        type(arms) is tuple and arms in (("patched",), ("placebo",), ("patched", "placebo")),
        "expected one candidate or the matched pair",
    )
    require(type(rows) is list and len(rows) == 16, "expected sixteen paired blocks")
    seen = set()
    for row in rows:
        require(
            type(row) is dict and row.keys() == {"worker", "block", "order", "times"},
            "unexpected step block fields",
        )
        worker, block = row["worker"], row["block"]
        require(
            type(worker) is type(block) is int
            and worker in (0, 1)
            and block in range(8)
            and (worker, block) not in seen,
            "missing or repeated step block",
        )
        seen.add((worker, block))
        require(
            row["order"] == [ARMS[i] for i in SQUARE[(worker + block) % 4]],
            "different step arm order",
        )
        times = row["times"]
        require(type(times) is dict and times.keys() == set(ARMS), "incomplete step arms")
        for values in times.values():
            require(
                type(values) is dict
                and values.keys() == set(STEPS)
                and all(type(v) is int and v > 0 for v in values.values())
                and sum(values.values()) < 2**63,
                "invalid eight-step clocks",
            )


def _peaks(values, counts, weight):
    largest = max(values.values())
    tied = [key for key in STEPS if values[key] == largest]
    for key in tied:
        counts[key] += weight / len(tied)
    return tied


def peak_profile(rows, arms):
    """Use one vote per block. Split each arm's histogram weight across all ties.

    The caller establishes whether the two candidate arms share the same cuts.
    The native repeat is a control and never part of the native reference.
    """
    _validate(rows, arms)
    counts = {
        field: dict.fromkeys(STEPS, Fraction(0))
        for field in ("native_peak_counts", "candidate_peak_counts", "anchor_counts")
    }
    weight = Fraction(1, len(arms))
    delta = fixed = relocated = moved = Fraction(0)
    for row in rows:
        native = row["times"]["native"]
        peaks = _peaks(native, counts["native_peak_counts"], Fraction(1))
        block_delta = block_fixed = block_extra = block_moved = 0
        for arm in arms:
            candidate = row["times"][arm]
            own = _peaks(candidate, counts["candidate_peak_counts"], weight)
            # peaks follows token order. max preserves the first equal key.
            anchor = max(peaks, key=candidate.__getitem__)
            counts["anchor_counts"][anchor] += weight
            change = candidate[own[0]] - native[anchor]
            at_native = candidate[anchor] - native[anchor]
            extra = candidate[own[0]] - candidate[anchor]
            disjoint = set(peaks).isdisjoint(own)
            require(
                change == at_native + extra and extra >= 0 and disjoint == (extra > 0),
                "inconsistent peak decomposition",
            )
            block_delta += change
            block_fixed += at_native
            block_extra += extra
            block_moved += int(disjoint)
        delta += block_delta * weight
        fixed += block_fixed * weight
        relocated += block_extra * weight
        moved += block_moved * weight
    n = len(rows)
    require(
        delta == fixed + relocated and all(sum(d.values()) == n for d in counts.values()),
        "inconsistent paired peak weights",
    )
    return dict(
        blocks=n,
        arms=list(arms),
        mean_delta_ns=float(delta / n),
        mean_at_native_peak_ns=float(fixed / n),
        mean_relocation_ns=float(relocated / n),
        relocation_rate=float(moved / n),
        peak_count_rule="split_block_across_arms_then_ties",
        **{field: {k: float(v) for k, v in values.items()} for field, values in counts.items()},
    )
