"""Audit fixed-position CPU regressions, forecast a diagnostic shortlist and retain vetoes."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

import switch_feasible_review as review
import switch_step_crossover as peaks
import switch_step_forecast as model
import switch_step_noise as noise
from switch_adaptation import _load
from switch_trial import digest, require, script_id

SCRIPTS = (
    "switch_step_feedback",
    "switch_step_noise",
    "switch_step_crossover",
    "switch_step_forecast",
)
GUARDS = {"first": "step1", "last": "step8", "worst": "worst", "decode": "decode"}


def extract(root, saved):
    """Only call after full parent replay. Bind the reopened raw clocks to its receipt."""
    report = saved["report"]
    plan = _load(root, "plan.json")
    workers = {m: _load(root, m + ".json") for m in plan["modes"]}
    require(
        digest(plan) == report["plan_sha256"] and digest(workers) == report["observations_sha256"],
        "different step observations",
    )
    blocks = defaultdict(dict)
    for worker, name in enumerate(review.parent.worker.DIRECT):
        for row in workers[name]["rows"]:
            block = row["block"]
            if block < 0:
                continue
            key = row["input"], row["limit"]
            record = blocks[key].setdefault(
                (worker, block), dict(worker=worker, block=block, order=[], times={})
            )
            s = row["stamps"]
            record["order"].append(row["arm"])
            record["times"][row["arm"]] = dict(
                zip(noise.STEPS, [b - a for a, b in zip(s[1:], s[2:])])
            )
            if row["arm"] == "native":
                record["share"] = (s[1] - s[0]) / (s[-1] - s[0])
    rows = []
    for c in report["results"]:
        raw = list(blocks.pop((c["input"], c["limit"])).values())
        native = median(v.pop("share") for v in raw)
        options = {}
        same = c["patched"] == c["tail"]
        arm_map = (
            {"patched": ("patched", "placebo")}
            if same
            else {"patched": ("patched",), "tail": ("placebo",)}
        )
        for name, arms in arm_map.items():
            prior = c["direct"]["original" if name == "patched" else "tail"]
            metrics = noise.assess(raw, arms)
            require(
                all(
                    metrics[v]["median_drop"] == prior["metrics"][k]["median_drop"]
                    and metrics[v]["veto"] == (k in prior["veto"])
                    for k, v in GUARDS.items()
                ),
                "changed decode checks",
            )
            options[name] = dict(
                cuts=c[name],
                passed=prior["passed"],
                native_prefill_share=native,
                total_margin=prior["metrics"]["total"]["median_drop"] - prior["floor"],
                metrics=metrics,
                peak=peaks.peak_profile(raw, arms),
            )
        rows.append(
            dict(
                input=c["input"],
                batch=c["batch"],
                limit=c["limit"],
                family=c["family"],
                native=c["native"],
                options=options,
            )
        )
    require(not blocks, "unbound step clocks")
    return review.audit.grouped(rows)


def compare(old, new):
    require(old["cuts"] == new["cuts"], "changed diagnostic schedule")
    left, right = old["metrics"], new["metrics"]
    keys = (*noise.STEPS, "worst", "decode")
    require(set(left) == set(right) == set(keys), "incomplete fixed-step check")

    def common(field):
        return [k for k in keys if left[k][field] and right[k][field]]

    recurring = common("veto")
    supported = common("supported")
    transient = [k for k in keys if left[k]["veto"] != right[k]["veto"]]
    interior = [k for k in noise.STEPS[1:-1] if left[k]["veto"] or right[k]["veto"]]
    return dict(
        cuts=old["cuts"],
        recurring=recurring,
        supported=supported,
        transient=transient,
        interior=interior,
        prior=old,
        repeat=new,
    )


def route(before, after, confirmation):
    old = {r["family"]: r for r in before}
    new = {r["family"]: r for r in after}
    index = model.key(confirmation)
    require(
        len(before) == len(after) == 2
        and old.keys() == new.keys() == {"distinct", "shared"}
        and all(model.key(r) == index for r in before + after)
        and all(
            old[f]["input"] == new[f]["input"]
            and old[f]["native"] == new[f]["native"]
            and old[f]["options"].keys()
            == new[f]["options"].keys()
            == old["shared"]["options"].keys()
            for f in old
        ),
        "incompatible paired panels",
    )
    options = {}
    for arm in sorted(old["shared"]["options"]):
        families = {f: compare(old[f]["options"][arm], new[f]["options"][arm]) for f in sorted(old)}
        a, b = families.values()
        require(a["cuts"] == b["cuts"], "different family cuts")
        core = sorted(set(a["supported"]) & set(b["supported"]))
        if core:
            action = "inspect_common_steps"
        elif a["supported"] or b["supported"]:
            action = "inspect_family_effect"
        elif any(f["recurring"] or f["transient"] for f in families.values()):
            action = "check_clock_stability"
        else:
            action = "preserve_previous_checks"
        options[arm] = dict(families=families, common=core, action=action)
    selected = confirmation["selected"]
    require(
        selected in {"native", *options} and confirmation["review"] is (selected != "native"),
        "unexpected upstream decision",
    )
    if confirmation["review"]:
        require(
            all(
                f["prior"]["passed"] and f["repeat"]["passed"] and f["cuts"] == confirmation["cuts"]
                for f in options[selected]["families"].values()
            ),
            "invalid previous review",
        )
    # Any newly visible interior threshold crossing requests investigation; a
    # diagnostic never overrides an upstream rejection, even if it is noisy.
    hold = confirmation["review"] and any(
        f["interior"] for f in options[selected]["families"].values()
    )
    return dict(
        batch=index[0],
        limit=index[1],
        options=options,
        upstream=confirmation,
        review=confirmation["review"] and not hold,
        selected="native" if hold else selected,
        cuts=old["distinct"]["native"] if hold else confirmation["cuts"],
        additional_hold=hold,
    )


def forecast_only(args):
    """Predict without opening the second panel. Use only its independently derivable design."""
    plan, _, _, _ = review.prepare(args, None)
    source = review.delivery.gdn._folder(args.onset)
    prior = _load(source, "result.json")
    require(digest(prior) == args.onset_sha256, "changed earlier evidence")
    old = extract(source, prior)
    retained = {model.key(d) for d in plan["decisions"] if d["retest"]}
    prices = [c for c in plan["prior_windows"]["cells"] if model.key(c) in retained]
    prediction = model.forecast(old, prices, args.budget_active_ns)
    prediction.update(
        schema="switch-step-prediction/v1",
        onset_sha256=digest(prior),
        required_workload_sha256=digest(plan["required_workload"]),
        scripts={n: script_id(n + ".py") for n in SCRIPTS},
        deployment_permitted=False,
    )
    return prediction, old, retained


def run(args):
    require(args.replay and args.expect and args.out is None, "replay only")
    prediction, old, retained = forecast_only(args)
    require(digest(prediction) == args.expect_prediction, "changed historical prediction")
    saved = review.run(args)
    report = saved["report"]
    new = extract(review.delivery.gdn._folder(args.replay), saved)
    require(retained == new.keys() and retained <= old.keys(), "different replication scope")
    choices = [
        route(old[model.key(c)], new[model.key(c)], c["confirmation"]) for c in report["choices"]
    ]
    return dict(
        schema="switch-step-feedback/v1",
        scope=report["scope"],
        scripts={n: script_id(n + ".py") for n in SCRIPTS},
        onset_sha256=prediction["onset_sha256"],
        feasible_sha256=digest(saved),
        prediction_sha256=digest(prediction),
        prediction=prediction,
        holdout=model.evaluate(prediction, new),
        choices=choices,
        actions=dict(Counter(o["action"] for d in choices for o in d["options"].values())),
        reviewed=sum(d["review"] for d in choices),
        required_workload=review.audit.workload(report["required_workload"]),
        synthetic=True,
        operator_generated=False,
        device_requested=False,
        business_requests_credited=0,
        query_rewrite_measured=False,
        default_enabled=False,
        service_evidence=False,
        quality_accepted=False,
        deployment_permitted=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("probe", "review", "extension", "timing", "decode", "onset"):
        parser.add_argument("--" + key, required=True, type=Path)
    for key in ("timing", "decode", "feedback", "onset"):
        parser.add_argument("--" + key + "-sha256", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--forecast-only", action="store_true")
    mode.add_argument("--replay", type=Path)
    parser.add_argument("--expect", help="Frozen independent retest receipt")
    parser.add_argument("--expect-prediction", help="Required forecast digest before retest replay")
    parser.add_argument("--budget-active-ns", type=int, required=True)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--expect-feedback")
    parser.set_defaults(out=None)
    args = parser.parse_args()
    if args.forecast_only:
        require(
            args.expect is args.expect_prediction is args.expect_feedback is None,
            "forecast does not accept held-out receipts",
        )
        prediction, _, _ = forecast_only(args)
        print(
            json.dumps(
                dict(prediction_sha256=digest(prediction), prediction=prediction), allow_nan=False
            )
        )
        return
    require(args.expect_prediction, "freeze the forecast before replay")
    data = run(args)
    pin = digest(data)
    if args.expect_feedback is not None:
        require(args.expect_feedback == pin, "different step feedback")
    if not args.full:
        rank = data["prediction"]["ranking"]
        data = {
            k: data[k]
            for k in (
                "actions",
                "prediction_sha256",
                "reviewed",
                "scope",
                "synthetic",
                "device_requested",
                "business_requests_credited",
                "query_rewrite_measured",
                "deployment_permitted",
            )
        }
        data["first_diagnostic"] = rank[0] if rank else None
    print(json.dumps(dict(feedback_sha256=pin, report=data), allow_nan=False))


if __name__ == "__main__":
    main()
