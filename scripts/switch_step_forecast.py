"""Price a CPU-only diagnostic shortlist using earlier margins and the existing ICM model."""

import math
from statistics import mean

import switch_planner as planner
from switch_trial import digest, require

TASKS = ("total", "first", "remaining")
SCALE = 0.05


def key(row):
    return row["batch"], row["limit"]


def _point(pair, name):
    """Minimum margin across families. These are screening signals, never approval."""
    r = pair[0]
    values = [f["options"][name] for f in pair]
    margins = [
        min(v["total_margin"] for v in values),
        min(v["metrics"]["step1"]["median_drop"] for v in values) + SCALE,
        min(
            metric["median_drop"]
            for v in values
            for k, metric in v["metrics"].items()
            if k != "step1"
        )
        + SCALE,
    ]
    cuts = values[0]["cuts"][:-8]
    require(values[0]["cuts"] == values[1]["cuts"], "different family schedules")
    return dict(
        batch=r["batch"],
        limit=r["limit"],
        name=name,
        cuts=cuts,
        features=[
            math.log2(r["batch"]) / 4,
            r["limit"] / 16,
            len(cuts) / 8,
            cuts[-1] / 16,
            sum(i == 1 for i in cuts) / 8,
            mean(v["native_prefill_share"] for v in values),
            max(v["metrics"]["step1"]["aa_mad"] for v in values) / SCALE,
        ],
        margins=margins,
        cleared=all(x > 0 for x in margins),
        eligible=all(v["passed"] for v in values),
    )


def points(groups):
    bank = {}
    for k, pair in sorted(groups.items()):
        require(
            len(pair) == 2
            and all(key(r) == k for r in pair)
            and {r["family"] for r in pair} == {"distinct", "shared"}
            and pair[0]["options"].keys() == pair[1]["options"].keys()
            and set(pair[0]["options"]) in ({"patched"}, {"patched", "tail"}),
            "different forecast families or options",
        )
        for arm in sorted(pair[0]["options"]):
            bank[k, arm] = _point(pair, arm)
    return bank


def forecast(history, prices, budget):
    """One indexed candidate per cost group. Do not select or refit from fresh clocks."""
    require(type(budget) is int and budget >= 0, "expected nonnegative CPU window budget")
    bank = points(history)
    candidates = []
    skipped = []
    selected = set()
    for cost in sorted(prices, key=key):
        k = key(cost)
        charge = cost["active_ns"]
        require(
            k in history and k not in selected and type(charge) is int and charge > 0,
            "invalid prior CPU price",
        )
        selected.add(k)
        choices = [v for (index, _), v in bank.items() if index == k]
        # Hold failed schedules out of the eligible set, but retain diagnostic controls.
        best = max(
            choices, key=lambda p: (p["eligible"], min(p["margins"]), p["name"] == "patched")
        )
        row = dict(best, active_ns=charge)
        (candidates if charge <= budget else skipped).append(row)
    require(selected and len(bank) >= 2, "missing candidate costs or training examples")
    output = dict(
        budget_active_ns=budget,
        training_rows=len(bank),
        training_sha256=digest(list(bank.values())),
        skipped=skipped,
        ranking=[],
        margin_order=list(TASKS),
        seed=719,
        draws=512,
        fitted_on="onset_only",
        device_requested=False,
        production_evidence=False,
    )
    if not candidates:
        return output
    mask = [
        [i != j and a["active_ns"] + b["active_ns"] <= budget for j, b in enumerate(candidates)]
        for i, a in enumerate(candidates)
    ]
    estimates = planner.search(
        [p["features"] for p in bank.values()],
        [[v / SCALE for v in p["margins"]] for p in bank.values()],
        [p["features"] for p in candidates],
        seed=output["seed"],
        draws=output["draws"],
        successors=mask,
    )
    for score in estimates:
        i = score["index"]
        row = candidates[i]
        require(
            0 <= score["one"] <= score["two"] <= 1 and all(map(math.isfinite, score["margins"])),
            "invalid diagnostic prediction",
        )
        output["ranking"].append(
            dict(
                row,
                one=score["one"],
                two=score["two"],
                predicted=[v * SCALE for v in score["margins"]],
                successors=[list(key(c)) for c, ok in zip(candidates, mask[i]) if ok],
            )
        )
    return output


def evaluate(prediction, observed):
    bank = points(observed)
    rows = []
    for p in prediction["ranking"]:
        q = bank[key(p), p["name"]]
        require(p["cuts"] == q["cuts"], "held-out schedule changed")
        rows.append(
            dict(
                batch=p["batch"],
                limit=p["limit"],
                name=p["name"],
                observed=q["margins"],
                cleared=q["cleared"],
                one_squared_error=(p["one"] - q["cleared"]) ** 2,
                reuse_squared_error=int(p["cleared"] != q["cleared"]),
            )
        )
    return dict(
        rows=rows,
        scored=len(rows),
        positive=sum(r["cleared"] for r in rows),
        one_brier=mean(r["one_squared_error"] for r in rows) if rows else None,
        reuse_brier=mean(r["reuse_squared_error"] for r in rows) if rows else None,
        always_negative_brier=mean(int(r["cleared"]) for r in rows) if rows else None,
        two_classes_observed=len({r["cleared"] for r in rows}) == 2,
        promotion_permitted=False,
        two_step_outcome=None,
        quality_accepted=False,
        deployment_permitted=False,
    )
