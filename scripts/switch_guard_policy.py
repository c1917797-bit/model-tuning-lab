"""Replay a two-stage CPU diagnostic decision without accessing a future outcome at selection."""

import math
from statistics import mean

import switch_adaptive_gp as gp
import switch_step_forecast as model
from switch_trial import digest, require

key = model.key


def _fit(bank, rows, forecast, *, observed=None, refine=True):
    """Use the original ICM. The conditioning datum must not refit the task covariance."""
    if not rows:
        return []
    x = [v["features"] for v in bank.values()]
    y = [[margin / model.SCALE for margin in v["margins"]] for v in bank.values()]
    if observed is not None:
        x.append(observed["features"])
        y.append([v / model.SCALE for v in observed["margins"]])
    mask = [[observed is None and list(key(b)) in a["successors"] for b in rows] for a in rows]
    estimates = gp.search(
        x,
        y,
        [r["features"] for r in rows],
        seed=forecast["seed"],
        draws=128,
        successors=mask,
        condition_last=observed is not None,
        refinement=refine,
    )
    result = []
    for score in estimates:
        row = rows[score["index"]]
        require(0 <= score["one"] <= score["two"] <= 1, "invalid integrated forecast")
        result.append(
            dict(
                batch=row["batch"],
                limit=row["limit"],
                name=row["name"],
                one=float(score["one"]),
                two=float(score["two"]),
                price_ns=row["active_ns"],
            )
        )
    return sorted(result, key=lambda r: (-r["two"], -r["one"], r["price_ns"], key(r)))


def freeze(bank, forecast, min_follow):
    require(digest(list(bank.values())) == forecast["training_sha256"], "different training panel")
    require(type(min_follow) in (float, int) and 0 <= min_follow <= 1, "invalid continuation floor")
    candidates = forecast["ranking"]
    require(len(set(map(key, candidates))) == len(candidates), "duplicate cost groups")
    budget = forecast["budget_active_ns"]
    for row in candidates:
        source = bank[key(row), row["name"]]
        require(
            0 < row["active_ns"] <= budget and all(row[k] == v for k, v in source.items()),
            "different indexed diagnostic",
        )
        allowed = {
            key(p)
            for p in candidates
            if key(p) != key(row) and p["active_ns"] + row["active_ns"] <= budget
        }
        require(allowed == set(map(tuple, row["successors"])), "changed budget mask")
    ranking = _fit(bank, candidates, forecast)
    coarse = _fit(bank, candidates, forecast, refine=False)
    initial = {key(c): c for c in coarse}
    stable = [key(x) for x in ranking] == [key(x) for x in coarse]
    return dict(
        schema="switch-guard-plan/v1",
        forecast_sha256=digest(forecast),
        budget_active_ns=budget,
        min_follow=min_follow,
        ranking=ranking,
        coarse_order_stable=stable,
        max_refinement_difference=max(
            (abs(r[k] - initial[key(r)][k]) for r in ranking for k in ("one", "two")), default=0.0
        ),
        selection="two_then_one_then_cheapest",
        cpu_only=True,
        device_requested=False,
        deployment_permitted=False,
    )


def _check_point(point, indexed):
    margins = point["margins"]
    require(
        point["cuts"] == indexed["cuts"]
        and key(point) == key(indexed)
        and point["name"] == indexed["name"]
        and len(margins) == 3
        and all(type(m) in (int, float) and math.isfinite(m) for m in margins)
        and point["cleared"] is all(m > 0 for m in margins),
        "different held-out schedule or margins",
    )


def advance(bank, forecast, plan, first, charged_ns):
    """Accept just the first observation. All query features and prices are historical."""
    require(
        digest(forecast) == plan["forecast_sha256"]
        and plan["ranking"]
        and digest(list(bank.values())) == forecast["training_sha256"],
        "unbound forecast",
    )
    require(type(charged_ns) is int and charged_ns > 0, "invalid realized CPU cost")
    rows = {key(p): p for p in forecast["ranking"]}
    previous = rows[key(plan["ranking"][0])]
    _check_point(first, previous)
    remaining = plan["budget_active_ns"] - charged_ns
    result = dict(
        first=list(key(previous)),
        charged_ns=charged_ns,
        remaining_ns=remaining,
        probabilities=[],
        second=None,
    )
    if first["cleared"] or remaining <= 0:
        return dict(result, stop="first_passed" if first["cleared"] else "budget_spent")
    choices = [
        r
        for k, r in rows.items()
        if list(k) in previous["successors"] and r["active_ns"] <= remaining
    ]
    if not choices:
        return dict(result, stop="no_affordable_successor")
    scores = _fit(
        bank,
        choices,
        forecast,
        observed=dict(features=previous["features"], margins=first["margins"]),
    )
    result["probabilities"] = scores
    if scores[0]["one"] < plan["min_follow"]:
        return dict(result, stop="below_floor")
    return dict(result, stop=None, second=list(key(scores[0])))


def replay(bank, forecast, plan, read):
    """Read the selected outcome and cost only after fixing each choice."""
    require(
        digest(plan) == digest(freeze(bank, forecast, plan["min_follow"])),
        "different frozen policy",
    )
    visits = []
    branch = None
    spent = 0
    stop = "no_affordable_start"
    if plan["ranking"]:
        current = key(plan["ranking"][0])
        for stage in range(2):
            indexed = next(r for r in forecast["ranking"] if key(r) == current)
            point, cost = read(current, indexed["name"])
            _check_point(point, indexed)
            require(type(cost) is int and cost > 0, "invalid observed CPU cost")
            spent += cost
            visits.append(
                dict(
                    batch=current[0],
                    limit=current[1],
                    name=point["name"],
                    active_ns=cost,
                    cleared=point["cleared"],
                )
            )
            if stage == 1:
                stop = "second_passed" if point["cleared"] else "two_misses"
                break
            branch = advance(bank, forecast, plan, point, cost)
            if branch["stop"] is not None:
                stop = branch["stop"]
                break
            current = tuple(branch["second"])
    return dict(
        visits=visits,
        branch=branch,
        stop=stop,
        spent_active_ns=spent,
        overshoot_ns=max(0, spent - plan["budget_active_ns"]),
        hypothetical=True,
        realized_savings_ns=None,
        production_evidence=False,
    )


def score(plan, observed):
    """Score only the indexed design per group, never count correlated alternates twice."""
    errors = []
    for p in plan["ranking"]:
        target = observed[key(p), p["name"]]
        errors.append((p["one"] - target["cleared"]) ** 2)
    positive = sum(observed[key(p), p["name"]]["cleared"] for p in plan["ranking"])
    return dict(
        scored=len(errors),
        positive=positive,
        one_brier=mean(errors) if errors else None,
        two_classes_observed=0 < positive < len(errors),
        promotion_permitted=False,
    )
