"""Identify phase shifts and offsetting decode time from verified, uninstrumented pairs."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path

import switch_decode_review as review
from switch_adaptation import _load
from switch_prefill_metrics import _consistent, _LAST, _metric
from switch_trial import digest, require, script_id

trial = review.worker.trial


def _phases(rows):
    """Report arithmetic attribution separately from the median decision statistic."""
    pairs = review.audit.metrics._blocks(rows)
    totals = {arm: Counter() for arm in ("native", "patch")}
    votes = {arm: Counter() for arm in totals}
    offsets = 0
    for paired in pairs:
        t = paired["times"]
        stages = {}
        for key, arms in (("native", ("native",)), ("patch", ("patched", "placebo"))):
            value = {
                m: Fraction(sum(t[arm][m] for arm in arms), len(arms)) for m in ("decode", "total")
            }
            value["prefill"] = value["total"] - value["decode"]
            stages[key] = value
            totals[key].update(value)
            votes[key].update([_phase(value)])
        if (
            stages["patch"]["prefill"] < stages["native"]["prefill"]
            and stages["patch"]["total"] >= stages["native"]["total"]
        ):
            offsets += 1
    native, patch = totals["native"], totals["patch"]
    saved = native["prefill"] - patch["prefill"]
    cost = patch["decode"] - native["decode"]
    require(saved - cost == native["total"] - patch["total"], "non-additive stage timings")

    def dominant(key):
        for phase in ("prefill", "decode"):
            if votes[key][phase] >= 6:
                return phase
        return "mixed"

    before, after = dominant("native"), dominant("patch")
    return dict(
        native_phase=before,
        patch_phase=after,
        shifted="mixed" not in (before, after) and before != after,
        prefill_saved_ns=float(saved),
        decode_added_ns=float(cost),
        net_saved_ns=float(saved - cost),
        offset_blocks=offsets,
        native_prefill_share=float(native["prefill"] / native["total"]),
        patch_prefill_share=float(patch["prefill"] / patch["total"]),
    )


def _phase(value):
    p, d = value["prefill"], value["decode"]
    return "prefill" if p > d else "decode" if d > p else "mixed"


def _risks(rows, guards):
    """Choose the next diagnostic. Lack of consistency never unblocks a failed guard."""
    data = review.audit.metrics._blocks(rows)
    evidence = {}
    for metric in guards:
        measure = _metric(data, "native", ("patched", "placebo"), metric)
        repeat = _metric(data, "native", ("repeat",), metric)
        floor = max(_LAST, measure["mad"], repeat["mad"], abs(repeat["median_drop"]))
        evidence[metric] = dict(
            losses=measure["losses"],
            paired_drop=float(measure["median_drop"]),
            native_repeat_drop=float(repeat["median_drop"]),
            diagnostic_floor=float(floor),
            consistent=_consistent(measure, floor, slower=True),
        )
    return evidence


def _sensitivity(rows):
    """Omit one whole block at a time. These overlapping subsets are not new votes."""
    data = review.audit.metrics._blocks(rows)
    findings = {}
    for metric in ("first", "decode", "last", "worst"):
        drops = [
            _metric(data[:i] + data[i + 1 :], "native", ("patched", "placebo"), metric)[
                "median_drop"
            ]
            for i in range(len(data))
        ]
        findings[metric] = dict(
            min_drop=float(min(drops)),
            max_drop=float(max(drops)),
            flagged=sum(d <= -_LAST for d in drops),
        )
    return findings


def explain(report, blocks):
    findings = []
    for cell in report["results"]:
        pairs = list(blocks[cell["input"], cell["limit"]].values())
        decision = cell["decision"]
        require(
            digest(review.audit.metrics.decide(pairs)) == digest(decision),
            "different phase evidence",
        )
        phase = _phases(pairs)
        risks = _risks(pairs, decision["regressions"])
        sensitivity = _sensitivity(pairs)
        if risks:
            action = (
                "inspect_decode"
                if any(r["consistent"] for r in risks.values())
                else "repeat_clocks"
            )
        elif not decision["passed"]:
            action = "retain_native"
        elif cell["previous"] == "negative_control":
            action = "inspect_reversal"
        else:
            action = "review_only"
        findings.append(
            dict(
                input=cell["input"],
                batch=cell["batch"],
                limit=cell["limit"],
                previous=cell["previous"],
                stage=phase,
                action=action,
                guards=decision["regressions"],
                guard_evidence=risks,
                leave_one_block_out=sensitivity,
                fragile_pass=decision["passed"] and any(v["flagged"] for v in sensitivity.values()),
                median_total_drop=decision["metrics"]["total"]["median_drop"],
            )
        )
    return findings


def run(args):
    require(args.replay is not None and args.out is None, "read-only decode report required")
    result = review.run(args)
    root = review.delivery.gdn._folder(args.replay)
    plan = _load(root, "plan.json")
    workers = {mode: _load(root, mode + ".json") for mode in review.worker.MODES}
    report = result["report"]
    require(
        digest(plan) == report["plan_sha256"] and digest(workers) == report["observations_sha256"],
        "panel changed during attribution",
    )
    blocks = defaultdict(dict)
    for mode in trial.TIMING:
        review.audit.collect(
            plan, workers[mode], mode, workers[review.worker.CHECK]["answers"], blocks, {}
        )
    findings = explain(report, blocks)
    return dict(
        schema="switch-decode-feedback/v1",
        scope=report["scope"],
        decode_sha256=digest(result),
        weights_sha256=plan["weights_sha256"],
        package_sha256=plan["package"]["archive_sha256"],
        script_sha256=script_id("switch_decode_feedback.py"),
        outcomes=dict(Counter(r["action"] for r in findings)),
        phase_shifts=sum(f["stage"]["shifted"] for f in findings),
        findings=findings,
        required_workload=report["required_workload"],
        choices=report["choices"],
        synthetic=True,
        service_evidence=False,
        device_requested=False,
        deployment_permitted=False,
        default_enabled=False,
        query_rewrite_measured=False,
        business_requests_credited=0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("probe", "review", "extension", "timing", "replay"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--timing-sha256", required=True)
    parser.add_argument("--expect", required=True)
    parser.set_defaults(out=None)
    print(json.dumps(run(parser.parse_args()), allow_nan=False, sort_keys=True))
