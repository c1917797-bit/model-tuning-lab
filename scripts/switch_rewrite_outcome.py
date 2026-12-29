"""Replay a later fixed-width observation as an offline holdout label only."""

import switch_rewrite_budget as budget
import switch_rewrite_history as history
import switch_rewrite_metrics as metrics
from switch_trial import digest, require


_QUALITY = "independent_quality_rejection"
_CONTROLS = {
    f"{control}.batch{width}.regression.{key}": control
    for control in (metrics.CONTROL, metrics.INCUMBENT)
    for width in metrics.WIDTHS
    for key in metrics._METRICS
}


def _classify(record, flags, reasons):
    """A retained record may still contain a decline. Use the audited flags."""
    prior, observed = set(reasons), set(flags)
    control = record["control"]
    matched = sorted(prior & observed)
    performance = observed - {_QUALITY}
    complete = control == metrics.INCUMBENT
    stable = record["valid_outputs"] and all(row["stable"] for row in record["batches"])
    clean = complete and stable and not performance
    status = "unscored"
    if _QUALITY in matched:
        status, why = "repeat_failure", "repeated_quality_rejection"
    elif performance and any(_CONTROLS.get(item) == control for item in prior):
        status, why = "repeat_failure", "stable_same_control_decline"
    elif not prior:
        why = "no_prior_hold"
    elif _QUALITY in prior:
        why = "quality_recovery_unverified"
    elif _QUALITY in observed:
        why = "new_quality_rejection"
    elif not stable:
        why = "invalid_or_unstable_output_or_timing"
    elif not complete:
        why = "missing_old_best_pair"
    elif performance:
        why = "different_control_decline"
    else:
        status, why = "possible_false_hold", "both_controls_without_decline"
    return dict(status=status, reasons=[why], matched_reasons=matched, clean_performance=clean)


def evaluate(entry, receipts, accounting, *, expected, reasons):
    """Rebuild the signed observation from originals before scoring a later attempt.

    The caller pairs independent histories by date and exact plan, and checks prior
    quality protocol comparability. Costs belong to the observed attempt, never
    to an unexecuted alternative. An empty reason list checks a comparison arm.
    """
    require(
        type(receipts) in (tuple, list) and len(receipts) in (2, 4),
        "need the full front pair or both pairs of receipts",
    )
    require(
        type(reasons) in (list, tuple)
        and all(type(r) is str and (r == _QUALITY or r in _CONTROLS) for r in reasons),
        "expected fixed-batch hold reasons",
    )
    reviewed = budget.book([entry], reviews=[expected])["recall"]["records"][0]
    require(
        reviewed["status"] != "different_plan"
        and type(accounting) is dict
        and digest(accounting.get("price")) == digest(entry["price"]),
        "outcome observation or price differs from the later plan",
    )
    prior = dict(prior=receipts[0], prior_coverage=receipts[1]) if len(receipts) == 4 else {}
    report, record = history.observe(entry["plan"], *receipts[-2:], accounting=accounting, **prior)
    require(
        digest(record) == reviewed["observation_sha256"],
        "replayed outcome differs from the independent review",
    )
    result = _classify(record, reviewed["reasons"], reasons)
    actual = report["separation"]["task"]["actual_by_purpose_ns"]
    measured = record["scope"] == "offline_engine"
    return dict(
        result,
        formal_ns=actual["benchmark"] if measured else None,
        failure_ns=actual["failure"] if measured else None,
    )
