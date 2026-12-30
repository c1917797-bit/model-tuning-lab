"""Distinguish a CPU decode review threshold from support for a repeatable slowdown."""

from switch_gdn_controls import ARMS, SQUARE
from switch_prefill_metrics import _LAST, _consistent, _metric
from switch_trial import require

STEPS = tuple(f"step{i}" for i in range(1, 9))


def _durations(t):
    require(
        type(t) is dict
        and t.keys() == set(STEPS)
        and all(type(x) is int and 0 < x < 2**63 for x in t.values())
        and sum(t.values()) < 2**63,
        "invalid eight-step decode clocks",
    )
    # Peaks can move between positions, including between repeats of the same cut.
    return dict(t, worst=max(t.values()), decode=sum(t.values()))


def _blocks(rows):
    require(type(rows) is list and len(rows) == 16, "expected sixteen measured blocks")
    seen, blocks = set(), []
    for row in rows:
        require(
            type(row) is dict and row.keys() == {"worker", "block", "times", "order"},
            "unexpected block fields",
        )
        worker, block = row["worker"], row["block"]
        require(
            type(worker) is int
            and worker in (0, 1)
            and type(block) is int
            and block in range(8)
            and (worker, block) not in seen,
            "missing or invalid worker block",
        )
        seen.add((worker, block))
        require(
            row["order"] == [ARMS[i] for i in SQUARE[(worker + block) % 4]],
            "different arm order",
        )
        clocks = row["times"]
        require(type(clocks) is dict and clocks.keys() == set(ARMS), "incomplete decode arms")
        blocks.append(dict(row, times={k: _durations(v) for k, v in clocks.items()}))
    return blocks


def _assess(blocks, halves, arms, key):
    aa = _metric(blocks, "native", ("repeat",), key)
    sample = _metric(blocks, "native", arms, key)
    drop = sample["median_drop"]
    floor = max(_LAST, abs(aa["median_drop"]), aa["mad"], sample["mad"])
    by_half = {i: _metric(part, "native", arms, key)["median_drop"] for i, part in halves.items()}
    by_arm = {
        arm: _metric(blocks, "native", (arm,), key)["median_drop"] if len(arms) > 1 else drop
        for arm in arms
    }
    # Repeats contribute one vote per block. A large A/A spread can weaken
    # attribution, but never cancels the independently applied review threshold.
    supported = (
        sample["losses"] >= 12
        and _consistent(sample, floor, slower=True)
        and max(by_half.values()) < 0
        and max(by_arm.values()) < 0
    )
    return dict(
        sample,
        median_drop=float(drop),
        mad=float(sample["mad"]),
        noise_floor=float(floor),
        aa_drop=float(aa["median_drop"]),
        aa_mad=float(aa["mad"]),
        by_half={k: float(v) for k, v in by_half.items()},
        by_arm={k: float(v) for k, v in by_arm.items()},
        veto=drop <= -_LAST,
        supported=supported,
    )


def assess(rows, arms):
    """Audit one verified prompt family, batch, limit and schedule. No pooling across cells."""
    require(
        arms in (("patched",), ("placebo",), ("patched", "placebo")),
        "unexpected decode contrast",
    )
    blocks = _blocks(rows)
    halves = {str(i): [r for r in blocks if r["block"] // 4 == i] for i in (0, 1)}
    return {k: _assess(blocks, halves, arms, k) for k in (*STEPS, "worst", "decode")}
