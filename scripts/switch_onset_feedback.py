"""Translate verified CPU first-step contrasts into bounded, non-deployable follow-up actions."""

import argparse
from collections import Counter
import json
from pathlib import Path

import switch_onset_review as review
from switch_prefill_metrics import _consistent
from switch_trial import digest, require, script_id


def _supported(metric, slower=False):
    return metric["losses" if slower else "wins"] >= 12 and _consistent(
        metric, max(0.05, metric["mad"]), slower=slower
    )


def _first_consistent(comparison, slower=False):
    """Do not use pooled support if either independent square reverses."""
    sign = -1 if slower else 1
    return _supported(comparison["metrics"]["first"], slower) and all(
        sign * p["drops"]["first"] > 0 for p in comparison["panels"]
    )


def diagnose(row, prior):
    """Test immediate components before using copied-cache contrasts as leads."""
    main = row["direct"]["original"]
    first = main["metrics"]["first"]
    previous = "first" in prior["guards"]
    flagged = "first" in main["veto"]
    stable = _first_consistent(main, True)
    means = main["costs"]["mean_added_ns"]
    components = [
        k for k in ("selection", "forward") if means[k] > 0 and _supported(main["metrics"][k], True)
    ]
    cross = {name: row["cross"][name]["status"] for name in ("source", "executor")}
    factors = [key for key, v in cross.items() if v == "consistent_slowdown"]
    probe = row["direct"]["tail_vs_original"]
    first_improved = bool(probe and _first_consistent(probe))
    split_supported = bool(probe and probe["passed"] and row["direct"]["tail"]["passed"])
    if not stable:
        action = "repeat_first_step" if flagged or previous else "check_full_schedule"
    elif means["first"] <= 0 or not components:
        action = "repeat_components"
    elif len(components) == 2:
        action = "inspect_both_components"
    elif means[components[0]] < means["first"] / 2:
        action = "repeat_components"
    elif components == ["selection"]:
        action = "inspect_selection"
    elif "interaction" in cross.values():
        action = "inspect_interaction"
    elif factors:
        action = "inspect_" + "_and_".join(factors)
    elif first_improved:
        action = "review_tail" if split_supported else "inspect_tail_cost"
    else:
        action = "inspect_immediate_forward"
    return dict(
        supported_components=components,
        square_first_drops=[p["drops"]["first"] for p in main["panels"]],
        batch=row["batch"],
        limit=row["limit"],
        input=row["input"],
        prior_flagged=previous,
        flagged=flagged,
        stable_slowdown=stable,
        source=cross["source"],
        executor=cross["executor"],
        action=action,
        first_drop=first["median_drop"],
        selection_added_ns=means["selection"],
        forward_added_ns=means["forward"],
        split_improves_first=first_improved,
        split_supported=split_supported,
        split_first_drop=probe["metrics"]["first"]["median_drop"] if probe else None,
        split_total_drop=probe["metrics"]["total"]["median_drop"] if probe else None,
    )


def summarize(saved, previous):
    report = saved["report"]
    require(
        report["synthetic"] is True
        and report["scope"] == "tiny_qwen3_next_cpu"
        and report["query_rewrite_measured"]
        is report["device_requested"]
        is report["service_evidence"]
        is report["deployment_permitted"]
        is False
        and report["business_requests_credited"] == 0
        and digest(report["required_workload"]) == digest(previous["required_workload"]),
        "different experiment or workload scope",
    )
    history = {(f["input"], f["limit"]): f for f in previous["findings"]}
    rows = [diagnose(r, history[r["input"], r["limit"]]) for r in report["results"]]
    return dict(
        schema="switch-onset-feedback/v1",
        scope=report["scope"],
        decode_feedback_sha256=digest(previous),
        onset_sha256=digest(saved),
        script_sha256=script_id("switch_onset_feedback.py"),
        package_sha256=previous["package_sha256"],
        weights_sha256=previous["weights_sha256"],
        findings=rows,
        choices=report["choices"],
        actions=dict(Counter(r["action"] for r in rows)),
        required_workload=report["required_workload"],
        synthetic=True,
        operator_generated=False,
        device_requested=False,
        default_enabled=False,
        quality_accepted=False,
        service_evidence=False,
        deployment_permitted=False,
        query_rewrite_measured=False,
        business_requests_credited=0,
    )


def run(args):
    previous = review.follow.run(
        argparse.Namespace(
            **dict(vars(args), replay=args.decode, out=None, expect=args.decode_sha256)
        )
    )
    if args.anchor:
        require(args.replay is args.expect is None, "anchor mode only accepts the prior experiment")
        return dict(
            feedback_sha256=digest(previous),
            scope=previous["scope"],
            synthetic=True,
            query_rewrite_measured=False,
        )
    require(args.replay and args.expect, "expected first-step directory and its external digest")
    pinned = argparse.Namespace(**dict(vars(args), out=None, feedback_sha256=digest(previous)))
    return summarize(review.run(pinned), previous)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("probe", "review", "extension", "timing", "decode"):
        cli.add_argument("--" + key, type=Path, required=True)
    for key in ("timing", "decode"):
        cli.add_argument("--" + key + "-sha256", required=True)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument(
        "--anchor",
        action="store_true",
        help="Print the prior decode feedback pin before collecting",
    )
    modes.add_argument("--replay", type=Path)
    cli.add_argument("--expect")
    print(json.dumps(run(cli.parse_args()), sort_keys=True, allow_nan=False))
