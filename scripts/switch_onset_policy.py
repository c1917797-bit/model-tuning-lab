"""Preserve paired first-step costs and compare the split-tail intervention."""

from fractions import Fraction
from statistics import median

from switch_decode_metrics import _durations
from switch_prefill_metrics import _consistent, _metric, _LAST, _TOTAL
from switch_trial import require

GUARDS = ("first", "last", "decode", "worst")


def durations(times, tail, selection):
    result = _durations(times)
    require(
        0 < tail < times["prefill_ns"] and 0 < selection < result["first"], "impossible subinterval"
    )
    return dict(
        result,
        tail=tail,
        prefill=times["prefill_ns"],
        selection=selection,
        forward=result["first"] - selection,
    )


def _summary(rows, reference, arms, metric):
    info = _metric(rows, reference, arms, metric)
    info.update(median_drop=float(info["median_drop"]), mad=float(info["mad"]))
    return info


def _check(rows, reference, arms):
    data = {
        name: _metric(rows, reference, arms, name)
        for name in ("total", "prefill", "tail", "selection", "forward", *GUARDS)
    }
    null = _metric(rows, "native", ("repeat",), "total")
    floor = max(_TOTAL, abs(null["median_drop"]), null["mad"], data["total"]["mad"])
    enough = data["total"]["wins"] >= 12 and _consistent(data["total"], floor)
    veto = [k for k in GUARDS if data[k]["median_drop"] <= -_LAST]
    # Check each four-block square from both processes together. A noisy second
    # square must not silently reverse the direction of the first.
    panels = []
    for epoch in (0, 1):
        block = [r for r in rows if r["block"] // 4 == epoch]
        require(len(block) == 8, "incomplete replication")
        scores = {k: _metric(block, reference, arms, k)["median_drop"] for k in ("total", *GUARDS)}
        panels.append(
            dict(
                passed=scores["total"] > 0 and all(scores[k] > -_LAST for k in GUARDS),
                drops={k: float(v) for k, v in scores.items()},
            )
        )
    stable = all(panel["passed"] for panel in panels)
    for m in data.values():
        m.update(median_drop=float(m["median_drop"]), mad=float(m["mad"]))
    return dict(
        passed=enough and not veto and stable,
        total_supported=enough,
        stable=stable,
        floor=float(floor),
        veto=veto,
        metrics=data,
        panels=panels,
        costs=_cost(rows, reference, arms),
    )


def _cost(rows, reference, arms):
    """Use mean nanoseconds for additive splits. Never subtract two relative medians."""

    def delta(m):
        return sum(
            Fraction(sum(r["times"][k][m] for k in arms), len(arms)) - r["times"][reference][m]
            for r in rows
        ) / len(rows)

    extra = {
        m: delta(m) for m in ("tail", "prefill", "first", "selection", "forward", "decode", "total")
    }
    require(
        extra["selection"] + extra["forward"] == extra["first"]
        and extra["prefill"] + extra["decode"] == extra["total"],
        "non-additive first step",
    )
    return dict(
        mean_added_ns={k: float(v) for k, v in extra.items()},
        reference_first_median_ns=float(median(row["times"][reference]["first"] for row in rows)),
    )


def compare(rows, same):
    require(
        len(rows) == 16
        and {(r["worker"], r["block"]) for r in rows}
        == {(i, j) for i in range(2) for j in range(8)},
        "incomplete direct timings",
    )
    orig = _check(rows, "native", ("patched", "placebo") if same else ("patched",))
    return dict(
        original=orig,
        tail=None if same else _check(rows, "native", ("placebo",)),
        tail_vs_original=None if same else _check(rows, "patched", ("placebo",)),
        native_repeat={k: _summary(rows, "native", ("repeat",), k) for k in ("total", "first")},
    )


def choose(rows):
    require(
        len(rows) == 2
        and {r["family"] for r in rows} == {"distinct", "shared"}
        and all(
            rows[0][k] == rows[1][k]
            for k in ("batch", "limit", "native", "patched", "tail", "prior_action")
        ),
        "a decision needs both matched prompt families",
    )
    first = rows[0]

    def supported(key):
        return all(r["direct"][key] is not None and r["direct"][key]["passed"] for r in rows)

    primary = supported("original")
    alternate = supported("tail")
    selected = "native"
    if first["prior_action"] == "review_patch" and primary:
        selected = "tail" if alternate and supported("tail_vs_original") else "patched"
        action = "review_patch"
    elif alternate and supported("tail_vs_original"):
        action = "review_tail_experiment"
    elif primary or alternate:
        action = "inspect_reversal"
    else:
        action = "retain_native"
    return dict(
        batch=first["batch"],
        limit=first["limit"],
        prior_action=first["prior_action"],
        original_supported=primary,
        split_supported=alternate,
        split_beats_original=supported("tail_vs_original"),
        action=action,
        cuts=first[selected],
    )
