"""Forward-only cross-model audit of reviewed joint service experiments.

Each prediction concerns the recorded treatment. Held-out measurements enter only
the evaluation. Predictive coverage does not quantify time or accelerator savings.
"""

from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import switch_joint_contract as jc
import switch_joint_evidence as evidence
import switch_joint_accounting as accounting_log
import switch_joint_transfer as transfer
import switch_memory as memory
from switch_trial import digest, require

STRATEGIES = ("zero", "nearest", "calibrated")


def _history(root, before):
    """Keep accepted and rejected labels. Do not count a relabelled receipt twice."""
    history, seen = [], set()
    for row in memory.inventory(root):
        if (
            row["review"] != "adopted"
            or row["category"] not in ("paired", "negative")
            or len(row["samples"]) != 1
            or (before and max(row["available"], row["date"]) >= before)
        ):
            continue
        sample = row["samples"][0]
        if not sample["target"]["workload"].startswith("joint-service-"):
            continue
        path = root / ".agents/experiments" / (row["id"] + ".yaml")
        require(not path.is_symlink() and path.resolve().is_relative_to(root), "nonlocal record")
        text = path.read_text(encoding="utf-8")
        require(hashlib.sha256(text.encode()).hexdigest() == row["sha256"], "changed record")
        record = memory.lessons.mapping(text, path.name)
        p, data = record["protocol"], record["results"]
        keys = memory._identities(sample)
        if "content_sha256" in data:
            keys.add(data["content_sha256"])
        require(all(map(evidence.identity, keys)) and seen.isdisjoint(keys), "duplicate evidence")
        seen.update(keys)
        require(
            p["name"] in (jc.PROTOCOL, jc.ARRIVALS)
            and p["scope"] == "service"
            and all(
                evidence.identity(p.get(k + "_sha256"))
                for k in ("case", "profile", "attestation", "config", "weight_index", "request")
            )
            and p["control"] != p["treatment"],
            "incomplete joint experiment identity",
        )
        history.append(dict(**row, record=record, sample=sample))
    return sorted(history, key=lambda r: (r["date"], r["id"]))


def _query(protocol, env, cases, noise, cost):
    """Construct a one-candidate ranking query solely from pre-measurement descriptors."""
    p = protocol
    if p["name"] == jc.ARRIVALS:
        # A redacted traffic digest cannot reconstruct the arrival schedule.
        case = cases.get(p["case_sha256"])
        if case is None:
            return None
    else:
        if p.get("traffic") is not None:
            return None  # Older fixed-batch receipt with a traffic forecast only.
        model = {k: env[k] for k in ("architecture", "framework", "dtype", "structure")}
        model.update(
            name=env["model"],
            config_sha256=p["config_sha256"],
            weight_index_sha256=p["weight_index_sha256"],
        )
        case = dict(
            model=model, hardware=p["hardware"], workloads=p["workloads"], baseline=p["control"]
        )
        if "baseline_goals" in p:
            case["baseline_goals"] = p["baseline_goals"]
    profile = dict(dominant=p["dominant"], evidence_sha256=p["profile_sha256"], synthetic=False)
    policy = dict(
        **p["limits"],
        **jc.transition_keys(p),
        scope=p["scope"],
        output_mode=p["output_mode"],
        references=p["references"],
        runtime_sha256=p["runtime_sha256"],
        attestation_sha256=p["attestation_sha256"],
        profile_sha256=p["profile_sha256"],
        case_sha256=digest(case),
        cache_rate_tolerance=(p.get("traffic") or {}).get("cache_rate_tolerance", 0),
        budget=1,
        repeats=p["repetitions"],
        same_device_count=False,
        allow_transfer=True,
        noise=noise,
        cost=cost,
    )
    evidence.validate_policy(case, profile, policy)
    require(
        digest(jc.memory_target(case, policy, profile, p["treatment"])) == digest(env),
        "holdout query does not reproduce the reviewed target",
    )
    return case, policy, profile


def _forecast(root, history, day, protocol, env, cases, noise, cost):
    """No held-out gain, decision or result is passed to the predictors."""
    query = _query(protocol, env, cases, noise, cost)
    output = dict(
        train_ids=[],
        blocked_by=[],
        nearest_id=None,
        abstention=None,
        predictions=dict(zero=0.0, nearest=None, calibrated=None),
        attempts=dict(zero=False, nearest=False, calibrated=False),
    )
    if query is None:
        output["abstention"] = "missing_executed_traffic_case"
        return output
    cfg = protocol["treatment"]
    neighbors = []
    for row in history:
        require(max(row["available"], row["date"]) < day, "future holdout training data")
        record = row["record"]
        if record["protocol"]["name"] != protocol["name"]:
            continue
        # Same model name, identical weights, layout or hardware drift are excluded
        # by exactly the same compatibility gate used by live joint ranking.
        vector = transfer._features(*query, cfg, record)
        if vector is None:
            continue
        sample = row["sample"]
        blocked = row["category"] == "negative" or not sample["matched"] or sample["gain"] <= cost
        output["train_ids"].append(row["id"])
        if blocked:
            output["blocked_by"].append(row["id"])
        neighbors.append((math.hypot(*vector[1:]), row["id"], sample, blocked))
    if not neighbors:
        output["abstention"] = "no_compatible_history"
        return output
    _, nearest, sample, blocked = min(neighbors)
    output["nearest_id"] = nearest
    if sample["matched"]:
        output["predictions"]["nearest"] = sample["gain"]
        output["attempts"]["nearest"] = not blocked
    fit = transfer.priors(root, *query, [cfg], before=day).get(digest(cfg))
    if fit is None:
        output["abstention"] = "negative_veto" if output["blocked_by"] else "uncertain_gain"
    else:
        require(
            not output["blocked_by"] and sorted(fit["ids"]) == sorted(output["train_ids"]),
            "transfer source set changed during holdout",
        )
        output["predictions"]["calibrated"] = fit["posterior"]
        output["attempts"]["calibrated"] = True
        output["net_lower"] = fit["net_lower"]
    return output


def _measured_cost(record):
    """Only mixed receipts expose validated, non-overlapping per-arm windows."""
    p = record["protocol"]
    seconds = None
    if p["name"] == jc.ARRIVALS:
        arms = ("control", "treatment")
        for arm in arms:
            topology = [p[arm][k] for k in ("tp", "dp", "pp")]
            require(
                all(type(v) is int and v > 0 for v in topology)
                and math.prod(topology) <= p["hardware"]["devices"],
                "inconsistent experiment device counts",
            )
        seconds = sum(
            p[arm]["tp"] * p[arm]["dp"] * p[arm]["pp"] * r["wall_ms"] / 1000
            for arm in arms
            for r in record["results"]["wall"][arm]
        )
    return dict(window_card_seconds=seconds, total_card_seconds=None, onboarding_hours=None)


def _strategy(trials, key):
    forecasts = [t for t in trials if t["predictions"][key] is not None]
    errors = [t["errors"][key] for t in forecasts if key in t["errors"]]
    attempts = [t for t in forecasts if t["attempts"][key]]
    harmed = sum(t["unsafe_or_unprofitable"] for t in attempts)
    return dict(
        predicted=len(forecasts),
        abstained=len(trials) - len(forecasts),
        coverage=len(forecasts) / len(trials) if trials else None,
        scored=len(errors),
        mae=mean(errors) if errors else None,
        attempts=len(attempts),
        negative_transfers=harmed,
        negative_transfer_rate=harmed / len(attempts) if attempts else None,
    )


def holdout(root=memory.ROOT, *, before=None, noise=0.1, cost=0.0, cases=None, accounting=None):
    """Use only evidence available strictly before each target experiment day."""
    require(
        evidence.positive(noise)
        and type(cost) in (float, int)
        and math.isfinite(cost)
        and cost >= 0,
        "invalid noise or cost",
    )
    cutoff = date.fromisoformat(before).isoformat() if before is not None else None
    root = Path(root).resolve()
    history = _history(root, cutoff)
    private = {digest(case): case for case in cases or []}
    trials = []
    for row in history:
        record = row["record"]
        earlier = [r for r in history if max(r["available"], r["date"]) < row["date"]]
        forecast = _forecast(
            root,
            earlier,
            row["date"],
            record["protocol"],
            record["environment"],
            private,
            noise,
            cost,
        )
        sample = row["sample"]
        gain = sample["gain"] if sample["matched"] else None
        trials.append(
            dict(
                id=row["id"],
                date=row["date"],
                available=row["available"],
                sha256=row["sha256"],
                model=sample["target"]["model"],
                decision=row["decision"],
                gain=gain,
                unsafe_or_unprofitable=row["category"] == "negative"
                or gain is None
                or gain <= cost,
                errors={
                    k: abs(score - gain)
                    for k, score in forecast["predictions"].items()
                    if score is not None and gain is not None
                },
                cost=_measured_cost(record),
                **forecast,
            )
        )
    common = [t for t in trials if len(t["errors"]) == len(STRATEGIES)]
    result = dict(
        schema="switch-joint-holdout/v1",
        status="comparable" if common else "no_common_labels" if trials else "no_joint_history",
        scope="Reviewed cross-model forecasts only. Window costs exclude setup, warmup and teardown.",
        negative_transfer_definition="Recommended transfer later rejected, unmatched or gain <= cost",
        error_scope="MAE on matched outcomes only. Common MAE requires all three forecasts.",
        before=cutoff,
        noise=noise,
        gain_cost_threshold=cost,
        targets=len(trials),
        strategies={k: _strategy(trials, k) for k in STRATEGIES},
        common=dict(
            count=len(common),
            mae={k: mean(t["errors"][k] for t in common) if common else None for k in STRATEGIES},
        ),
        trials=trials,
        deployment_permitted=False,
    )
    if accounting is not None:
        result["accounting"] = accounting_log.attach(history, trials, accounting, before=cutoff)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=memory.ROOT)
    parser.add_argument("--accounting", type=Path, help="Private reviewed cost bundle")
    parser.add_argument("--before", help="Exclusive experiment and review cutoff (YYYY-MM-DD)")
    parser.add_argument("--noise", type=float, default=0.1)
    parser.add_argument("--cost", type=float, default=0.0, help="Minimum gain ratio, not card time")
    parser.add_argument(
        "--case", type=Path, action="append", default=[], help="Private mixed case JSON"
    )
    args = parser.parse_args()
    cases = [json.loads(p.read_text(encoding="utf-8")) for p in args.case]
    result = holdout(
        args.root,
        before=args.before,
        noise=args.noise,
        cost=args.cost,
        cases=cases,
        accounting=args.accounting,
    )
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
