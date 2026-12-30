"""Paired CPU first-step diagnostics for cache source crossed with execution model."""

from fractions import Fraction
from statistics import median

from switch_gdn_controls import SQUARE
from switch_prefill_metrics import _metric
from switch_trial import require

ARMS = ("nn", "np", "pn", "pp")
_MIN_PAIRS = 12
_MIN_DROP = Fraction(5, 100)


def _validate(rows):
    require(type(rows) is list and len(rows) == 16, "expected sixteen onset blocks")
    seen = set()
    for row in rows:
        require(
            type(row) is dict and row.keys() == {"worker", "block", "order", "times"},
            "unexpected onset fields",
        )
        worker, block = row["worker"], row["block"]
        require(
            type(worker) is int
            and worker in (0, 1)
            and type(block) is int
            and block in range(8)
            and (worker, block) not in seen,
            "invalid or duplicate onset block",
        )
        seen.add((worker, block))
        require(
            row["order"] == [ARMS[i] for i in SQUARE[(worker + block) % 4]],
            "unexpected onset order",
        )
        times = row["times"]
        require(
            type(times) is dict
            and times.keys() == set(ARMS)
            and all(type(t) is int and 0 < t < 2**63 for t in times.values()),
            "invalid onset clocks",
        )


def _edge(blocks, ref, arm):
    metric = _metric(blocks, ref, (arm,), "ns")
    center, mad = metric["median_drop"], metric["mad"]
    floor = max(_MIN_DROP, mad)
    sign = (center > 0) - (center < 0)
    counts = metric["wins"] if sign > 0 else metric["losses"]
    strata = [metric["reference_first"], metric["candidate_first"], *metric["by_worker"].values()]
    same_direction = all(sign * x > 0 for x in strata)
    supported = abs(center) > floor and counts >= _MIN_PAIRS and same_direction
    return dict(
        metric,
        median_drop=float(center),
        mad=float(mad),
        floor=float(floor),
        direction_consistent=same_direction,
        supported=supported,
    )


def _factor(blocks, contrasts):
    edges = {f"{arm}_vs_{ref}": _edge(blocks, ref, arm) for ref, arm in contrasts}
    # Two marginal 12/16 wins need not agree in the same 12 blocks.
    signs = []
    for row in blocks:
        t = row["times"]
        signs.append([t[ref]["ns"] - t[arm]["ns"] for ref, arm in contrasts])
    wins = sum(min(pair) > 0 for pair in signs)
    losses = sum(max(pair) < 0 for pair in signs)
    faster_slower = sum(a > 0 > b for a, b in signs)
    slower_faster = sum(a < 0 < b for a, b in signs)
    agreed = all(e["supported"] for e in edges.values())
    a, b = (e["median_drop"] for e in edges.values())
    status = "inconclusive"
    if a * b < 0:
        confirmed = faster_slower if a > 0 else slower_faster
        status = "interaction" if agreed and confirmed >= _MIN_PAIRS else "direction_conflict"
    elif agreed and wins >= _MIN_PAIRS:
        status = "consistent_improvement"
    elif agreed and losses >= _MIN_PAIRS:
        status = "consistent_slowdown"
    return dict(
        status=status,
        edges=edges,
        joint_wins=wins,
        joint_losses=losses,
        opposite_blocks=faster_slower + slower_faster,
    )


def decide(rows):
    """Assume independently verified inputs and copied cache state for each forward."""
    _validate(rows)
    blocks = [dict(row, times={k: {"ns": v} for k, v in row["times"].items()}) for row in rows]
    # The ratio of ratios is descriptive only. A diagonal timing difference
    # cannot identify the cause, even when both endpoint times are stable.
    interaction = []
    for row in rows:
        t = row["times"]
        interaction.append(1 - Fraction(t["pp"] * t["nn"], t["np"] * t["pn"]))
    center = median(interaction)
    return dict(
        source=_factor(blocks, (("nn", "pn"), ("np", "pp"))),
        executor=_factor(blocks, (("nn", "np"), ("pn", "pp"))),
        interaction=dict(
            median_drop=float(center),
            mad=float(median(abs(x - center) for x in interaction)),
        ),
        scope="tiny_qwen3_next_cpu",
        service_evidence=False,
        deployment_permitted=False,
        device_requested=False,
    )
