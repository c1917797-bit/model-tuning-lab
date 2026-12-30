"""Paired CPU diagnostics for a 16-token prefill followed by eight single steps."""

from switch_gdn_controls import ARMS, SQUARE
from switch_prefill_metrics import _consistent, _metric, _LAST, _TOTAL
from switch_trial import require

_GUARDS = ("decode", "first", "last", "worst")


def _durations(timing):
    require(type(timing) is dict and timing.keys() == {"prefill_ns", "steps_ns"}, "clock fields")
    start, steps = timing["prefill_ns"], timing["steps_ns"]
    require(
        type(steps) is list
        and len(steps) == 8
        and all(type(t) is int and 0 < t < 2**63 for t in (start, *steps))
        and start + sum(steps) < 2**63,
        "expected prefill and eight positive decode clocks",
    )
    # Each execution has its own slowest step. Averaging the two traces first
    # could hide a stall that occurred at different positions in each run.
    return dict(
        total=start + sum(steps),
        short=start + steps[0],
        decode=sum(steps),
        first=steps[0],
        last=steps[-1],
        worst=max(steps),
    )


def _blocks(rows):
    require(type(rows) is list and len(rows) == 8, "expected eight paired blocks")
    seen, blocks = set(), []
    for row in rows:
        require(
            type(row) is dict and row.keys() == {"worker", "block", "order", "times"},
            "unexpected block fields",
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
        require(
            row["order"] == [ARMS[i] for i in SQUARE[(worker + block) % 4]],
            "decode arm order",
        )
        times = row["times"]
        require(type(times) is dict and times.keys() == set(ARMS), "incomplete decode arms")
        blocks.append(dict(row, times={k: _durations(v) for k, v in times.items()}))
    return blocks


def decide(rows):
    """Assess one validated batch and schedule. Never count patch repeats as independent votes."""
    blocks = _blocks(rows)

    def compare(*arms):
        return {k: _metric(blocks, "native", arms, k) for k in ("total", "short", *_GUARDS)}

    null = compare("repeat")
    metrics = compare("placebo", "patched")
    total, aa = metrics["total"], null["total"]
    floor = max(_TOTAL, total["mad"], abs(aa["median_drop"]), aa["mad"])
    faster = _consistent(total, floor)
    # A slow median triggers review even when the sample is too noisy to
    # attribute that slowdown. Keep exact ratios through both boundary tests.
    risks = [k for k in _GUARDS if metrics[k]["median_drop"] <= -_LAST]
    for group in (metrics, null):
        for item in group.values():
            item.update(median_drop=float(item["median_drop"]), mad=float(item["mad"]))
    reason = "total_improved" if faster else "insufficient_total"
    return dict(
        passed=faster and not risks,
        reason="decode_regression" if risks else reason,
        total_supported=faster,
        total_floor=float(floor),
        regressions=risks,
        metrics=metrics,
        native_repeat=null,
        scope="tiny_qwen3_next_cpu",
        service_evidence=False,
        deployment_permitted=False,
        device_requested=False,
    )
