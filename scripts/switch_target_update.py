"""Use paired repeats from a verified joint receipt for one target update."""

from fractions import Fraction
import math
from statistics import median

import numpy as np

import switch_joint_contract as jc
import switch_hypic_mix as mix
import switch_pair_risk as risk
from switch_joint_transfer import _paired_sd
from switch_trial import digest, require
from switch_tuning import calibrate as update
from switch_tuning import metrics, positive


def _fixed_rates(summary, cell):
    # Reuse the verifier's metric, never an arm aggregate supplied by a caller.
    by_arm = {"control": [], "treatment": []}
    for pair in cell["pairs"][1:]:
        for batch in pair:
            arm = "control" if batch["arm"] == "control" else "treatment"
            score, _ = metrics(
                dict(requests=batch["requests"]), summary["workload"], cell["reference"]
            )
            by_arm[arm].append(
                mix.completed_rate(batch) if "hypic_tail_ns" in batch else score["throughput_tps"]
            )
    return by_arm


def rates_pin(row):
    """Keep ordered repeats bound to the reviewed execution, content and workload order."""
    return digest(
        [
            "switch-joint-paired-rates/v1",
            row["request_sha256"],
            row["content_sha256"],
            row["evidence"],
            [cell["workload"] for cell in row["cells"]],
            row["paired_rates"],
        ]
    )


def check_rates(row, repeats):
    rates = row.get("paired_rates")
    require(
        type(repeats) is int
        and 3 <= repeats <= 10
        and type(rates) is list
        and len(rates) == len(row["cells"]),
        "invalid paired workload count",
    )
    for cell, sides in zip(row["cells"], rates):
        require(
            type(sides) is dict and set(sides) == {"control", "treatment"},
            "invalid paired arms",
        )
        for arm, values in sides.items():
            require(
                type(values) is list
                and len(values) == repeats
                and all(map(positive, values))
                and median(values) == cell[arm]["throughput_tps"],
                "different target median or repeats",
            )


def _dispersion(row, receipt):
    require(
        row["candidate"] == receipt["candidate"]
        and row["request_sha256"] == receipt["request_sha256"]
        and row["content_sha256"]
        == digest([receipt["protocol"], receipt["request_sha256"], receipt["cells"]]),
        "different target receipt",
    )
    if receipt["protocol"] == jc.ARRIVALS:
        _, gain = risk.joint(row["cells"], dict(throughput_ratio=1), wall=row["wall"])
        return replay_noise(row), gain
    cells = receipt["cells"]
    require(
        receipt["protocol"] == jc.PROTOCOL and len(cells) == len(row["cells"]),
        "different target workloads",
    )
    rates = [_fixed_rates(summary, cell) for summary, cell in zip(row["cells"], cells)]
    require(
        "paired_rates" not in row or digest(row["paired_rates"]) == digest(rates),
        "different target pairs",
    )
    verified = dict(row, paired_rates=rates)
    check_rates(verified, len(cells[0]["pairs"]) - 1)
    _, gain = risk.joint(row["cells"], dict(throughput_ratio=1), fixed=rates)
    return replay_noise(verified), gain


def replay_noise(row):
    """After check_rates or validate_trace. Never use a caller's confidence or posterior."""
    if "wall" in row:
        # All cohorts shared a clock. Only the two wall rates define this gain.
        wall = row["wall"]
        control = [r["throughput_tps"] for r in wall["control"]]
        treatment = [r["throughput_tps"] for r in wall["treatment"]]
        return dict(
            method="paired_wall",
            repeats=len(control),
            paired_sd=_paired_sd(control, treatment),
        )
    rates = row["paired_rates"]
    spreads = [_paired_sd(s["control"], s["treatment"]) for s in rates]
    weights = [summary["workload"]["weight"] for summary in row["cells"]]
    total = sum(weights)
    # The different workload runs need not be independent or synchronized.
    # Bound std(sum p_i X_i) by sum p_i std(X_i) over all possible correlations.
    bound = math.fsum((w / total) * sd for w, sd in zip(weights, spreads))
    return dict(
        method="paired_weighted_bound",
        repeats=len(rates[0]["control"]),
        workload_sd=spreads,
        paired_sd=bound,
    )


def calibrate(row, prior, noise, cost, *, receipt):
    """Internal, after evidence.verify and prior/sample disjointness checks in rank.plan."""
    if mix.missed(row) and not row["hard_failures"]:
        return dict(route="review", reason="HYPIC fallback changed the planned mix")
    nominal = update(row, prior, noise, cost)
    if nominal.get("posterior") is None:
        return nominal
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            obs, pooled_gain = _dispersion(row, receipt)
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
    if fit["route"] == "review_candidate" and pooled_gain <= Fraction(str(cost)):
        fit.update(route="review", reason="pooled throughput did not clear cost")
    fit["target_noise"] = dict(
        **obs,
        configured=noise,
        effective=effective,
        nominal_net_lower=nominal["net_lower"],
    )
    return fit
