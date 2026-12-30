"""Separate a tiny CPU sensitivity check from required query_rewrite acceptance."""

import argparse
from collections import Counter
import json
from pathlib import Path

import switch_prefill_metrics as metrics
import switch_prefill_timing as timing
import switch_query_rewrite as rewrite
from switch_trial import digest, require, script_id

# Post-collection sensitivity check. Preserve the predeclared paired test verbatim.
LAST_LIMIT = float(metrics._LAST)


def _screen(result):
    arm = result["selected_arm"]
    require(arm in ("patched", "placebo"), "no selected patch")
    audit = result["audit"]
    view = audit["combined"] or audit[arm]
    require(view["passed"] is True and view["last_regression"] is False, "failed paired test")
    last = view["last_ns"]
    hold = last["median_drop"] <= -LAST_LIMIT
    return dict(
        batch=result["batch"],
        limit=result["limit"],
        cuts=result["cuts"],
        original_reason=result["reason"],
        total_drop=view["total_ns"]["median_drop"],
        last_drop=last["median_drop"],
        last_losses=last["losses"],
        paired_last_floor=view["last_floor"],
        disposition="recheck_last_step" if hold else "review_patch",
    )


def summarize(receipt, expected):
    require(digest(receipt) == expected, "different timing receipt")
    report = receipt["report"]
    require(
        report["schema"] == "switch-prefill-timing/v1"
        and report["scope"] == "tiny_qwen3_next_cpu"
        and report["synthetic"] is True
        and report["service_evidence"]
        is report["device_requested"]
        is report["deployment_permitted"]
        is report["quality_accepted"]
        is report["default_enabled"]
        is False,
        "expected the synthetic CPU panel only",
    )
    candidates = [_screen(row) for row in report["results"] if row["action"] == "review_patch"]
    selected = {
        (c["batch"], c["limit"]): c["cuts"]
        for c in report["choices"]
        if c["action"] == "review_patch"
    }
    require(
        len(candidates) == len(selected) == report["outcomes"].get("review_patch", 0)
        and {(c["batch"], c["limit"]): c["cuts"] for c in candidates} == selected,
        "different candidates",
    )

    # Rebuild from the repository's original bytes, with no supplied measurements.
    original = rewrite.inspect()
    require(original["timing_measured"] is False, "unexpected benchmark measurement")
    return dict(
        schema="switch-prefill-followup/v1",
        scripts={
            name: script_id(name + ".py")
            for name in (
                "switch_prefill_followup",
                "switch_query_rewrite",
                "switch_rewrite_dataset",
                "switch_rewrite_metrics",
            )
        },
        timing_sha256=expected,
        scope=report["scope"],
        synthetic=True,
        post_hoc=True,
        last_loss_limit=LAST_LIMIT,
        original_outcomes=report["outcomes"],
        dispositions=dict(Counter(r["disposition"] for r in candidates)),
        candidates=candidates,
        query_rewrite_measured=False,
        business_requests_credited=0,
        required_workload=original,
        service_evidence=False,
        deployment_permitted=False,
        quality_accepted=False,
        device_requested=False,
        default_enabled=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("probe", "review", "extension", "replay"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--expect", required=True, help="External result_sha256 from paired collection"
    )
    args = parser.parse_args()
    saved = timing.run(
        args.probe, args.review, args.extension, replay=args.replay, expect=args.expect
    )
    print(json.dumps(summarize(saved, args.expect), allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
