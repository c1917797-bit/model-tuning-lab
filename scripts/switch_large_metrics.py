"""Reconcile fixed-width switch measurements before considering a quality pass.

The final observation is private. It binds the entire closed performance chain,
including its real leases. The supplemental rows never contribute to a rate.
"""

from fractions import Fraction
from statistics import median

import switch_rewrite_history as history
import switch_rewrite_metrics as metrics
from switch_rewrite_dataset import COMMON, ROWS, empty_matrix
from switch_trial import require


def _rates(runs):
    """Keep the one-nanosecond boundary until after strict comparisons."""
    counts = [run["requests"] for run in runs]
    spans = [run["measured_ns"] for run in runs]
    require(counts and all(n == COMMON for n in counts), "expected the common primary cohort")
    return median(Fraction(n, t) for n, t in zip(counts, spans)), Fraction(sum(counts), sum(spans))


def _check(control, row, tail):
    reasons = list(row["reasons"])
    rates = [_rates(row["arms"][name]["runs"]) for name in (control, metrics.CANDIDATE)]
    for kind, a, b in zip(("median", "pooled"), *rates):
        if a == b:
            reasons.append(kind + "_tie.requests_per_s")
        elif b < a:
            key = ("pooled_" if kind == "pooled" else "") + "regression.requests_per_s"
            if "regression.requests_per_s" not in reasons and key not in reasons:
                reasons.append(key)
    if tail is not None:
        # A long or fast supplemental cohort cannot affect the main latency
        # distribution. Its output failures still invalidate this width.
        for name, arm in tail["arms"].items():
            if not arm["output_consistent"]:
                reasons.append("tail." + name + ".output_drift")
            if not arm["all_nonempty_stops"]:
                reasons.append("tail." + name + ".empty_or_nonstop")
    return dict(
        control=control,
        batch=row["batch"],
        passed=not reasons,
        reasons=reasons,
        same_tokenizer=row["same_tokenizer"],
        median_requests_ratio=float(rates[1][0] / rates[0][0]),
        pooled_requests_ratio=float(rates[1][1] / rates[0][1]),
    )


def assess(plan, receipts, accounting):
    """Accept the first two or all four original receipts, in execution order."""
    result = dict(
        status="missing",
        passed=False,
        veto=False,
        reasons=["need_performance_receipts"],
        fixed_batch_matrix=empty_matrix(),
        observation=None,
        checks=[],
        device_requested=False,
        service_evidence=False,
        quality_evidence=False,
        deployment_permitted=False,
    )
    if receipts is None or (type(receipts) in (tuple, list) and not receipts):
        return result
    require(
        type(plan) is dict
        and plan.get("scope") in ("fixture", "offline_engine")
        and type(receipts) in (tuple, list)
        and len(receipts) in (2, 4)
        and all(type(r) is dict for r in receipts),
        "expected the two or four fixed-batch originals",
    )
    complete = len(receipts) == 4
    prior = dict(prior=receipts[0], prior_coverage=receipts[1]) if complete else {}
    # observe validates both stages and their shared register together. A
    # four-stage ledger cannot be truncated to manufacture a front ledger.
    report, observation = history.observe(plan, *receipts[-2:], accounting=accounting, **prior)
    stages = []
    if complete:
        # The shared replay already enforced front coverage and output stops.
        # Recover per-run integers for the stricter first-stage rate check.
        stages.append((metrics.verify(plan, receipts[0]), None))
    stages.append((report["primary"], report["coverage"]))
    checks = [
        _check(stage["control"], row, tail["batches"][i] if tail is not None else None)
        for stage, tail in stages
        for i, row in enumerate(stage["batches"])
    ]
    reasons = [
        f"{c['control']}.batch{c['batch']}.{reason}" for c in checks for reason in c["reasons"]
    ]
    reasons.extend(report["separation"]["budget_reasons"])
    if not report["valid_outputs"] and "invalid_outputs" not in reasons:
        reasons.append("invalid_outputs")
    engine = plan["scope"] == "offline_engine"
    regression = any(
        reason.startswith(("regression.", "pooled_regression."))
        for check in checks
        for reason in check["reasons"]
    )
    if not engine:
        status = "diagnostic_only"
    elif regression:
        status = "regression"
    elif reasons:
        status = "inconclusive"
    elif not complete:
        status = "needs_old_best"
    else:
        status = "passed"
    if not complete:
        reasons.append("missing_old_best")
    result.update(
        status=status,
        passed=status == "passed",
        veto=engine and regression,
        reasons=reasons,
        checks=checks,
        rows_per_width=ROWS,
        fixed_batch_matrix=report["fixed_batch_matrix"],
        observation=observation,
    )
    return result
