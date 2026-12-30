"""Online calibration and paired prequential scoring of verified joint GP forecasts."""

import math
from statistics import mean

from switch_trial import digest, require

TASKS = ("ttft", "tpot", "throughput")
MIN_PREFIX = 5
PRIOR = 4
CLIP = 8.0


def fit(history):
    """Regularize standardized raw forecast errors toward zero bias and unit variance."""
    residuals = [r["z"] for r in history if r["z"] is not None]
    n = len(residuals)
    state = dict(
        active=n >= MIN_PREFIX,
        residuals=n,
        minimum=MIN_PREFIX,
        status="active" if n >= MIN_PREFIX else "insufficient_history",
    )
    if not state["active"]:
        return state
    require(
        all(len(z) == len(TASKS) and all(map(math.isfinite, z)) for z in residuals),
        "invalid standardized residuals",
    )
    bias, scale = [], []
    for column in zip(*residuals):
        z = [max(-CLIP, min(CLIP, v)) for v in column]
        weight = n + PRIOR
        center = math.fsum(z) / weight
        # Include the pseudo-observations' variance and their offset from the new
        # center, then account for uncertainty in that center. Never narrow the GP.
        total = PRIOR * (1 + center**2) + math.fsum((v - center) ** 2 for v in z)
        bias.append(center)
        scale.append(max(1.0, math.sqrt(total / weight * (1 + 1 / weight))))
    return dict(
        state, bias_z=bias, scale=scale, clipped=sum(abs(v) > CLIP for z in residuals for v in z)
    )


def _snapshot(prediction):
    """Save both acquisition horizons, but score only the attempted first trial."""
    fields = (
        "sd",
        "task_pass_probability",
        "one",
        "two",
        "pass_probability",
        "expected_card_seconds",
        "continuation_probability",
        "pass_probability_per_card_second",
    )
    return dict(
        margins=prediction.get("predicted_margins", prediction.get("margins")),
        **{k: prediction[k] for k in fields if k in prediction},
    )


def commitment(state, candidate):
    return digest(
        [state, candidate["candidate"], _snapshot(candidate["raw_gp"]), _snapshot(candidate)]
    )


def observe(step, verified):
    """Called after verification. Both prior forecasts were frozen before this observation."""
    req = step["request"]
    chosen = step["ranking"][0]
    require(req["candidate"] == verified["candidate"] == chosen["candidate"], "forecast drift")
    state = step["gp_calibration"]
    trial = dict(
        step=req["step"],
        candidate=req["candidate"],
        evidence=verified["evidence"],
        content_sha256=verified["content_sha256"],
        fit=state,
        raw=None,
        calibrated=None,
        actual=None,
        z=None,
    )
    if "raw_gp" in chosen:
        trial["raw"] = _snapshot(chosen["raw_gp"])
        if state["active"]:
            trial["calibrated"] = _snapshot(chosen.get("shadow_gp", chosen))
    if verified["hard_failures"]:
        return dict(trial, status="quality_excluded")
    if verified.get("replay_mix", {}).get("matched") is False:
        return dict(trial, status="replay_excluded")
    if trial["raw"] is None:
        return dict(trial, status="cold_start")
    actual, raw = verified["margins"], trial["raw"]
    require(
        len(actual) == len(raw["margins"]) == len(raw["sd"]) == len(TASKS)
        and all(math.isfinite(v) for v in actual)
        and all(math.isfinite(s) and s > 0 for s in raw["sd"]),
        "missing joint forecast uncertainty",
    )
    z = [(y - mu) / sd for y, mu, sd in zip(actual, raw["margins"], raw["sd"])]
    require(all(map(math.isfinite, z)), "nonfinite standardized residual")
    return dict(trial, actual=actual, z=z, status="paired" if state["active"] else "raw_only")


def _metrics(rows, method):
    if not rows:
        return None
    tasks = {}
    for i, name in enumerate(TASKS):
        errors = [r[method]["margins"][i] - r["actual"][i] for r in rows]
        tasks[name] = dict(
            mae=mean(map(abs, errors)),
            brier=mean(
                (r[method]["task_pass_probability"][i] - (r["actual"][i] >= 0)) ** 2 for r in rows
            ),
            coverage_95=mean(abs(e) <= 1.96 * r[method]["sd"][i] for e, r in zip(errors, rows)),
            mean_sd=mean(r[method]["sd"][i] for r in rows),
        )
    return dict(
        joint_brier=mean((r[method]["one"] - (min(r["actual"]) >= 0)) ** 2 for r in rows),
        tasks=tasks,
    )


def report(history, *, enabled):
    paired = [r for r in history if r["status"] == "paired"]
    return dict(
        mode="opt_in" if enabled else "shadow",
        ready_for_next_prediction=fit(history)["active"],
        status="evaluated" if paired else "insufficient_history",
        scope="One-step paired scores on verified selected layouts in chronological prefix order.",
        residuals=sum(r["z"] is not None for r in history),
        evaluated=len(paired),
        cold_start=sum(r["status"] == "cold_start" for r in history),
        excluded=sum(r["status"] in ("quality_excluded", "replay_excluded") for r in history),
        raw=_metrics(paired, "raw"),
        calibrated=_metrics(paired, "calibrated"),
        trials=history,
    )
