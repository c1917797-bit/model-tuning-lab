"""Only replay CPU timing panels. Separate selection, observed branch and outcome scoring."""

import argparse
import json
from pathlib import Path

import switch_guard_panel as panel
import switch_guard_policy as policy
import switch_step_feedback as previous
from switch_adaptation import _load
from switch_feasible_cost import account
from switch_trial import digest, require, script_id

SOURCES = (
    "switch_guard_replay",
    "switch_guard_policy",
    "switch_guard_panel",
    "switch_guard_signs",
    "switch_guard_anchor",
    "switch_adaptive_gp",
)
model = policy.model


def freeze(args):
    forecast, groups, _ = previous.forecast_only(args)
    require(digest(forecast) == args.expect_prediction, "changed prior prediction")
    bank = model.points(groups)
    design = policy.freeze(bank, forecast, args.min_follow)
    return (
        dict(
            design=design,
            scripts={s: script_id(s + ".py") for s in SOURCES},
            scope="tiny_qwen3_next_cpu",
            synthetic=True,
        ),
        forecast,
        bank,
    )


def receipts(path, pin):
    root = previous.review.delivery.gdn._folder(path)
    saved = _load(root, "result.json")
    plan = _load(root, "plan.json")
    workers = {m: _load(root, m + ".json") for m in plan["modes"]}
    require(
        digest(saved) == pin
        and digest(plan) == saved["report"]["plan_sha256"]
        and digest(workers) == saved["report"]["observations_sha256"],
        "different CPU record",
    )
    return plan, {k: workers[k] for k in previous.review.parent.worker.DIRECT}


def held_out(feedback):
    """Both prompt families must be present. Use verified realized costs only at reveal."""
    groups = {}
    for c in feedback["choices"]:
        b, n = model.key(c)
        groups[b, n] = [
            dict(
                batch=b,
                limit=n,
                family=f,
                options={k: v["families"][f]["repeat"] for k, v in c["options"].items()},
            )
            for f in ("distinct", "shared")
        ]
    return model.points(groups)


def run(args):
    frozen, forecast, bank = freeze(args)
    require(digest(frozen) == args.expect_design, "changed advance policy")
    feedback = previous.run(args)
    require(digest(feedback) == args.expect_feedback, "different step feedback")
    _, first = receipts(args.onset, args.onset_sha256)
    plan, second = receipts(args.replay, args.expect)
    checks = panel.inspect(feedback, panel.unpack(first), panel.unpack(second))
    observed = held_out(feedback)
    groups = sorted(set(k for k, _ in observed))
    costs = account(plan, second, groups)
    prices = {model.key(c): c["active_ns"] for c in costs["cells"]}

    def read(index, name):
        return observed[index, name], prices[index]

    policy_plan = frozen["design"]
    execution = policy.replay(bank, forecast, policy_plan, read)
    # This alternative is a diagnostic counterfactual, never an executed policy.
    unrestricted = policy.freeze(bank, forecast, 0)
    baseline = policy.replay(bank, forecast, unrestricted, read)
    score = policy.score(policy_plan, observed)
    holdout = feedback["holdout"]
    require(
        score["scored"] == holdout["scored"] and score["positive"] == holdout["positive"],
        "changed outcome definition",
    )
    return dict(
        schema="switch-guard-replay/v1",
        design_sha256=digest(frozen),
        frozen=frozen,
        previous_sha256=digest(feedback),
        checks=checks,
        adaptive=execution,
        zero_floor=baseline,
        integrated_score=score,
        original_score=holdout,
        all_diagnostics=len(observed),
        all_cleared=sum(o["cleared"] for o in observed.values()),
        required_workload=previous.review.audit.workload(feedback["required_workload"]),
        scope=feedback["scope"],
        synthetic=True,
        business_requests_credited=0,
        device_requested=False,
        query_rewrite_measured=False,
        quality_accepted=False,
        deployment_permitted=False,
        default_enabled=False,
        service_evidence=False,
        promotion_permitted=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("probe", "review", "extension", "timing", "decode", "onset"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("timing", "decode", "feedback", "onset"):
        parser.add_argument("--" + name + "-sha256", required=True)
    parser.add_argument("--expect-prediction", required=True)
    parser.add_argument("--budget-active-ns", type=int, required=True)
    parser.add_argument("--min-follow", type=float, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--design", action="store_true")
    mode.add_argument("--replay", type=Path)
    for arg in ("--expect", "--expect-feedback", "--expect-design", "--expect-result"):
        parser.add_argument(arg)
    parser.add_argument("--full", action="store_true")
    parser.set_defaults(out=None)
    args = parser.parse_args()
    if args.design:
        require(
            args.expect is args.expect_feedback is args.expect_design is args.expect_result is None,
            "design only uses historical observations",
        )
        data, _, _ = freeze(args)
        print(json.dumps(dict(design_sha256=digest(data), plan=data), allow_nan=False))
        return
    require(args.expect and args.expect_feedback and args.expect_design, "missing replay digest")
    report = run(args)
    pin = digest(report)
    if args.expect_result is not None:
        require(args.expect_result == pin, "changed simultaneous audit")
    if not args.full:
        report = dict(
            actions=report["checks"]["actions"],
            adaptive=report["adaptive"],
            integrated_score=report["integrated_score"],
            scope=report["scope"],
            deployment_permitted=False,
            query_rewrite_measured=False,
        )
    print(json.dumps(dict(result_sha256=pin, report=report), allow_nan=False))


if __name__ == "__main__":
    main()
