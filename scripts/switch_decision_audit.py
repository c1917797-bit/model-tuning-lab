"""Paired numerical sensitivity on one verified decision. Never emit a trial request."""

from switch_planner import EFFICIENCY
from switch_screen_budget import NS
from switch_trial import digest, require

STOP = "stop"
SCHEMA = "switch-decision-audit/v1"


def _metric(step):
    if "continuation_floor" in step:
        return "continuation_value"
    if "arrival_guidance" in step:
        from switch_arrival_guidance import SCORE

        return SCORE
    return EFFICIENCY if step.get("objective") == EFFICIENCY else step["method"]


def _scores(step, metric):
    values = {row["candidate"]: row[metric] for row in step["ranking"]}
    if metric == "continuation_value":
        values[STOP] = 0.0
    return values


def _leader(step, scores):
    row = step["ranking"][0]
    choice = STOP if step["action"] == "efficiency_stop" else step["request"]["candidate"]
    require(
        choice in scores and scores[choice] == max(scores.values()), "inconsistent audit winner"
    )
    runner = max((k for k in scores if k != choice), key=scores.get, default=None)
    return dict(
        action=step["action"],
        choice=choice,
        value=scores[choice],
        runner=runner,
        gap=None if runner is None else scores[choice] - scores[runner],
        finalists=sorted(k for k in scores if k != STOP),
        best_candidate=row["candidate"],
        first_probability=row["one"],
        two_step_probability=row["two"],
        **{
            k: row[k]
            for k in ("pass_probability", "continuation_probability", "expected_card_seconds")
            if k in row
        },
    )


def summary(base, reseed, refined):
    """Compare the same pair on each design, including the zero-value stop option."""
    steps = (base, reseed, refined)
    metric = _metric(base)
    require(all(_metric(step) == metric for step in steps), "different audit objectives")
    scores = [_scores(step, metric) for step in steps]
    leaders = [_leader(step, table) for step, table in zip(steps, scores)]
    selected = leaders[0]["choice"]
    pairs = []
    for key in sorted(set.intersection(*(set(s) for s in scores)) - {selected}):
        gaps = [s[selected] - s[key] for s in scores]
        pairs.append(
            dict(
                challenger=key,
                gaps=gaps,
                minimum=min(gaps),
                spread=max(gaps) - min(gaps),
            )
        )
    changed = any(row["choice"] != selected for row in leaders)
    pool_changed = any(s.keys() != scores[0].keys() for s in scores)
    if changed:
        status = "action_changed"
    elif pool_changed:
        status = "pool_changed"
    elif not pairs:
        status = "no_alternative"
    elif any(p["minimum"] == 0 for p in pairs):
        status = "primary_tie"
    elif any(p["minimum"] <= p["spread"] for p in pairs):
        status = "near_tie"
    else:
        status = "stable"
    return dict(
        status=status,
        metric=metric,
        action_changed=changed,
        pool_changed=pool_changed,
        runs=leaders,
        pairs=pairs,
    )


def boundary(probability, floor, screen_ns, left_ns, terminal_ns):
    """Largest affordable validation bill that still merits a final attempt.

    Hold the pre-miss rate and the verified current screen reserve fixed.
    Admission is integer-valued, while the strict efficiency test must mirror
    the existing solver's operations and relative tie tolerance exactly.
    """
    from switch_joint_rank import continuation_value

    cap = left_ns - screen_ns
    require(0 <= terminal_ns <= cap, "unaffordable audit candidate")

    def profitable(ns):
        cost = screen_ns / NS + probability * (ns / NS)
        return continuation_value(probability, floor, cost) > 0

    lo, hi = -1, cap + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if profitable(mid):
            lo = mid
        else:
            hi = mid
    return dict(
        screen_ns=screen_ns,
        terminal_ns=terminal_ns,
        affordable_through_ns=cap,
        profitable_through_ns=lo if lo >= 0 else None,
        profitable_at_quote=terminal_ns <= lo,
        headroom_ns=lo - terminal_ns if lo >= 0 else None,
        first_rejection="budget" if lo == cap else "efficiency",
    )


def audit(step, rerun, budget, *, adaptive):
    """Rerun the final ranking only. Retain the prior rate and all hard gates."""
    report = dict(
        schema=SCHEMA,
        scope="returned_finalists",
        decision_sha256=digest(step),
        solver="adaptive" if adaptive else "legacy",
        service_evidence=False,
        device_requested=False,
        deployment_permitted=False,
    )
    if step.get("method") not in ("one", "two") or step["action"] not in (
        "screen",
        "efficiency_stop",
    ):
        return dict(report, status="not_scored", reason=step.get("method", step["action"]))
    trials = [dict(seed=7, draws=128), dict(seed=31, draws=128), dict(seed=53, draws=256)]
    if adaptive:
        trials[-1]["refinement"] = True
    second, third = (rerun(params) for params in trials[1:])
    report.update(summary(step, second, third))
    graph = step.get("lookahead_graph")
    if graph is not None:
        require(
            all(trial.get("lookahead_graph") == graph for trial in (second, third)),
            "lookahead eligibility or costs changed during audit",
        )
        report["lookahead_graph"] = graph
        if graph["candidates"] > 12 and graph["directed_edges"]:
            # Compare search width at a fixed prefix, independently of
            # numerical stability. Do not mix the two policies' histories.
            limited = rerun({}, bounded=True)
            metric = report["metric"]
            require(
                limited.get("action") == "screen"
                and limited["method"] == "two"
                and _metric(limited) == metric
                and limited.get("screen_budget") == step.get("screen_budget")
                and limited.get("held") == step.get("held"),
                "incomparable shortlist replay",
            )
            previous = _leader(limited, _scores(limited, metric))
            selected = report["runs"][0]
            report["shortlist_comparison"] = dict(
                metric=metric,
                bounded_choice=previous["choice"],
                full_choice=selected["choice"],
                changed=selected["choice"] != previous["choice"],
                bounded_score=previous["value"],
                full_score=selected["value"],
                score_delta=selected["value"] - previous["value"],
                previously_listed=selected["choice"] in previous["finalists"],
            )
    for row, design in zip(report["runs"], trials):
        row["design"] = design
    if "continuation_floor" in step:
        threshold = step["continuation_floor"]
        limits = {}
        for row in step["ranking"]:
            cut = boundary(
                row["pass_probability"],
                threshold,
                budget.screen(row),
                budget.left,
                budget.terminal(row),
            )
            require(
                cut["profitable_at_quote"] == (row["continuation_value"] > 0),
                "continuation accounting drift",
            )
            limits[row["candidate"]] = cut
        report.update(
            frozen_rate=threshold,
            rewrite_reserved=budget.reserved,
            fee_limits=limits,
        )
    return report
