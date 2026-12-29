"""Use paired repeats from a verified joint receipt for one target update."""

import math
from statistics import median

import numpy as np

import switch_joint_contract as jc
from switch_joint_transfer import _paired_sd
from switch_trial import digest, require
from switch_tuning import calibrate as update
from switch_tuning import metrics


def _fixed_sd(summary, cell):
    # Reuse the verifier's metric, never an arm aggregate supplied by a caller.
    by_arm = {"control": [], "treatment": []}
    for pair in cell["pairs"][1:]:
        for batch in pair:
            arm = "control" if batch["arm"] == "control" else "treatment"
            score, _ = metrics(
                dict(requests=batch["requests"]), summary["workload"], cell["reference"]
            )
            by_arm[arm].append(score["throughput_tps"])
    for arm, rates in by_arm.items():
        require(median(rates) == summary[arm]["throughput_tps"], "different target median")
    return _paired_sd(by_arm["control"], by_arm["treatment"])


def _dispersion(row, receipt):
    require(
        row["candidate"] == receipt["candidate"]
        and row["request_sha256"] == receipt["request_sha256"]
        and row["content_sha256"]
        == digest([receipt["protocol"], receipt["request_sha256"], receipt["cells"]]),
        "different target receipt",
    )
    if receipt["protocol"] == jc.ARRIVALS:
        # All cohorts shared a clock. Only the two wall rates define this gain.
        wall = row["wall"]
        control = [r["throughput_tps"] for r in wall["control"]]
        treatment = [r["throughput_tps"] for r in wall["treatment"]]
        return dict(
            method="paired_wall",
            repeats=len(control),
            paired_sd=_paired_sd(control, treatment),
        )
    cells = receipt["cells"]
    require(
        receipt["protocol"] == jc.PROTOCOL and len(cells) == len(row["cells"]),
        "different target workloads",
    )
    spreads = [_fixed_sd(summary, cell) for summary, cell in zip(row["cells"], cells)]
    weights = [summary["workload"]["weight"] for summary in row["cells"]]
    total = sum(weights)
    # The different workload runs need not be independent or synchronized.
    # Bound std(sum p_i X_i) by sum p_i std(X_i) over all possible correlations.
    bound = math.fsum((w / total) * sd for w, sd in zip(weights, spreads))
    return dict(
        method="paired_weighted_bound",
        repeats=len(cells[0]["pairs"]) - 1,
        workload_sd=spreads,
        paired_sd=bound,
    )


def calibrate(row, prior, noise, cost, *, receipt):
    """Internal, after evidence.verify and prior/sample disjointness checks in rank.plan."""
    nominal = update(row, prior, noise, cost)
    if nominal.get("posterior") is None:
        return nominal
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            obs = _dispersion(row, receipt)
        if not math.isfinite(obs["paired_sd"]):
            raise FloatingPointError
    except ArithmeticError:
        return dict(
            route="review",
            reason="unstable target dispersion",
            sources=nominal["sources"],
            prior=None,
            posterior=None,
            sd=None,
            net_lower=None,
        )
    effective = max(noise, obs["paired_sd"])
    fit = nominal if effective == noise else update(row, prior, effective, cost)
    # A wider likelihood can move the posterior back toward a favorable
    # source prior. Increased target uncertainty may never undo a rejection.
    if nominal["route"] != "review_candidate" and fit["route"] == "review_candidate":
        fit.update(route="review", reason="rejected at configured target noise")
    fit["target_noise"] = dict(
        **obs,
        configured=noise,
        effective=effective,
        nominal_net_lower=nominal["net_lower"],
    )
    return fit
