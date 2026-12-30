"""Forward-only cross-model audit of reviewed joint service experiments.

Each prediction concerns the recorded treatment. Held-out measurements enter only
the evaluation. Predictive coverage does not quantify time or accelerator savings.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
import json
import math
from pathlib import Path
from statistics import mean

import switch_joint_contract as jc
import switch_joint_evidence as evidence
import switch_joint_accounting as accounting_log
import switch_joint_transfer as transfer
import switch_memory as memory
import switch_transfer_slices as slices
from switch_trial import digest, require
from switch_cost import _load, _unique

STRATEGIES = ("zero", "nearest", "calibrated")


def _query(protocol, env, cases, noise, cost):
    """Construct a one-candidate ranking query solely from pre-measurement descriptors."""
    p = protocol
    if "chunked_prefill" not in p:
        return None  # The legacy workload signature did not distinguish enabled and disabled.
    if p["name"] == jc.ARRIVALS:
        # A redacted traffic digest cannot reconstruct the arrival schedule.
        case = cases.get(p["case_sha256"])
        if case is None:
            return None
        if "pipeline" not in p and "layer_types" in case["model"]:
            # An old arrival receipt may predate pipeline attestation. Validate
            # its original case pin above but never backfill a new positive pin.
            model = dict(case["model"])
            model.pop("layer_types")
            case = dict(case, model=model)
    else:
        if p.get("traffic") is not None:
            return None  # Older fixed-batch receipt with a traffic forecast only.
        model = {k: env[k] for k in ("architecture", "framework", "dtype", "structure")}
        model.update(
            name=env["model"],
            config_sha256=p["config_sha256"],
            weight_index_sha256=p["weight_index_sha256"],
        )
        if "pipeline" in p:
            model["layer_types"] = p["pipeline"]["layer_types"]
        case = dict(
            model=model,
            hardware=p["hardware"],
            workloads=p["workloads"],
            baseline=p["control"],
            chunked_prefill=jc.prefill_mode(p),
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


def _forecast(history, day, protocol, env, cases, noise, cost, runtime_reviews):
    """No held-out gain, decision or result is passed to the predictors."""
    query = _query(protocol, env, cases, noise, cost)
    output = dict(
        candidate_ids=[],
        train_ids=[],
        fit_status="not_run",
        source_audit={},
        held_sources={},
        blocked_by=[],
        exact_ids=[],
        source_groups=[],
        unverified_runtimes=[],
        pipeline_exclusions={},
        target_vetoes=[],
        nearest_id=None,
        raw_nearest=None,
        abstention=None,
        predictions=dict(zero=0.0, nearest=None, calibrated=None),
        attempts=dict(zero=False, nearest=False, calibrated=False),
    )
    if query is None:
        output["abstention"] = (
            "chunked_prefill_unknown"
            if "chunked_prefill" not in protocol
            else "missing_executed_traffic_case"
        )
        output["source_audit"] = dict.fromkeys((r["id"] for r in history), output["abstention"])
        return output
    cfg = protocol["treatment"]
    case, policy, profile = query
    policy["runtime_reviews"] = runtime_reviews
    group = transfer._groups(
        history, case, policy, profile, [cfg], day, audit=output["source_audit"]
    )[digest(cfg)]
    require(len(output["source_audit"]) == len(history), "incomplete source audit")
    output["blocked_by"] = group["blocked_by"]
    output["exact_ids"] = group["exact_ids"]
    output["unverified_runtimes"] = group["unverified"]
    output["pipeline_exclusions"] = group["pipeline_exclusions"]
    output["target_vetoes"] = [row["id"] for row in group["target_vetoes"]]
    neighbors = []
    for row, vector, blocked, _ in group["rows"]:
        output["candidate_ids"].append(row["id"])
        neighbors.append((math.hypot(*vector[1:]), row["id"], row["sample"], blocked))
    if neighbors:
        _, nearest, sample, blocked = min(neighbors)
        output["nearest_id"] = nearest
        if sample["matched"]:
            # Keep the numerical baseline visible even when the policy cannot
            # borrow this evidence. A different neighbor may have vetoed it.
            output["raw_nearest"] = sample["gain"]
            if not (group["blocked_by"] or group["exact_ids"]):
                output["predictions"]["nearest"] = sample["gain"]
                output["attempts"]["nearest"] = not blocked
    fit = transfer._fit(case, policy, group, audit=output)
    if output["blocked_by"]:
        output["abstention"] = "negative_veto"
    elif output["exact_ids"]:
        output["abstention"] = "exact_history"
    elif not neighbors:
        excluded = group["pipeline_exclusions"].values()
        output["abstention"] = (
            "runtime_review_required"
            if group["unverified"]
            else "pipeline_mismatch"
            if "pipeline_mismatch" in excluded
            else "pipeline_unknown"
            if excluded
            else "no_compatible_history"
        )
    elif fit is None:
        output["abstention"] = "uncertain_gain"
    else:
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


def _strategy(trials, key, *, opportunities=None):
    # A cohort of attempts still uses all opportunities in the selected
    # window or slice for coverage. Errors and harm use their own denominators.
    total = len(trials) if opportunities is None else opportunities
    require(total >= len(trials), "fewer opportunities than selected trials")
    forecasts = [t for t in trials if t["predictions"][key] is not None]
    errors = [t["errors"][key] for t in forecasts if key in t["errors"]]
    attempts = [t for t in forecasts if t["attempts"][key]]
    harmed = sum(t["unsafe_or_unprofitable"] for t in attempts)
    return dict(
        predicted=len(forecasts),
        abstained=total - len(forecasts),
        coverage=len(forecasts) / total if total else None,
        scored=len(errors),
        mae=mean(errors) if errors else None,
        attempts=len(attempts),
        negative_transfers=harmed,
        negative_transfer_rate=harmed / len(attempts) if attempts else None,
    )


def _common(trials):
    common = [t for t in trials if all(k in t["errors"] for k in STRATEGIES)]
    return dict(
        count=len(common),
        mae={k: mean(t["errors"][k] for t in common) if common else None for k in STRATEGIES},
    )


def _card_ns(trial, entries):
    """Reconstruct exact ticks only after accounting.attach accepted the reservation."""
    cost = trial["cost"]
    if cost["total_card_seconds"] is None:
        return None
    entry = entries[trial["id"]]
    require(digest(entry) == cost["accounting_sha256"], "changed reservation")
    total = 0
    active = None
    for event in entry["reservation"]["events"]:
        if event["event"] == "allocate":
            active = event
        elif event["event"] == "release":
            total += (event["ns"] - active["ns"]) * active["cards"]
            active = None
    require(total > 0 and active is None, "incomplete reservation")
    return total


def _hours(rows):
    hours = [row["cost"]["onboarding_hours"] for row in rows]
    return math.fsum(hours) if hours and None not in hours else None


def _attempt_costs(attempts, key, charged, threshold, *, details=False):
    """Audit the paid pairs only. A recorded control can itself be a rebased layout."""
    total = sum(charged[t["id"]] for t in attempts)
    buckets = dict(
        negative_transfer=0,
        unmatched=0,
        no_net_gain=0,
        nonpositive_gain=0,
        rejected_above_threshold=0,
    )
    pairs = {}
    outcomes = {}
    for t in attempts:
        identity, gain = t["id"], t["gain"]
        ns = charged[identity]
        outcome = "positive"
        if t["unsafe_or_unprofitable"]:
            buckets["negative_transfer"] += ns
            if gain is None:
                outcome = "unmatched"
            elif t.get("no_net_gain", gain <= threshold):
                outcome = "no_net_gain"
                if t.get("nonpositive_gain", gain <= 0):
                    buckets["nonpositive_gain"] += ns
            else:
                outcome = "rejected_above_threshold"
            buckets[outcome] += ns
        if details:
            outcomes[identity] = dict(card_ns=ns, outcome=outcome)
        if gain is not None:
            # Compare errors on exactly the same recorded intervention. The
            # zero forecast has wider coverage, so its pooled MAE is unsuitable.
            pairs[identity] = dict(
                gain_vs_frozen_control=gain,
                error_delta_vs_zero=t["errors"][key] - t["errors"]["zero"],
            )
    result = dict(
        attempt_card_ns=total,
        attempt_onboarding_hours=_hours(attempts),
        paired_targets=pairs,
        paired_mae_delta_vs_zero=mean(p["error_delta_vs_zero"] for p in pairs.values())
        if pairs
        else None,
    )
    if details:
        result["attempted_targets"] = outcomes
    for bucket, amount in buckets.items():
        result[bucket + "_card_ns"] = amount
        result[bucket + "_cost_share"] = amount / total if total else None
    return result


def _added(row):
    return bool(row.get("held_sources")) and row["attempts"]["calibrated"]


def _review_comparison(trials, *, charged=None, threshold=0.0):
    """Compare decisions on the same opportunities, never on a cheaper filtered ledger.

    The pooled rule always abstained when any compatible source needed review.
    Otherwise both rules run the identical fit. The common attempts therefore
    share predictions and only the added attempts change outcomes.
    """
    key = "calibrated"
    pooled = [t for t in trials if not t.get("held_sources")]
    shared = [t for t in pooled if t["attempts"][key]]
    added = [t for t in trials if _added(t)]

    def summary(rows):
        result = _strategy(rows, key, opportunities=len(trials))
        if charged is not None:
            attempts = [t for t in rows if t["attempts"][key]]
            result.update(_attempt_costs(attempts, key, charged, threshold, details=True))
        return result

    return dict(
        pooled=summary(pooled),
        grouped=summary(trials),
        shared=summary(shared),
        added=summary(added),
        neither=len(trials) - len(shared) - len(added),
    )


def _dependencies(trial):
    """Direct inputs to the frozen decision, including vetoes without a fit."""
    # Even on abstention we reconstructed the raw nearest neighbor. The
    # fitting subset must never remove an already consumed historical lease.
    candidates = trial.get("candidate_ids", trial["train_ids"])
    return set(candidates).union(trial["exact_ids"], trial["blocked_by"])


def _eligibility(trials):
    """Count each visible source once per target. Vetoes can overlap candidates."""
    dispositions = Counter(reason for t in trials for reason in t.get("source_audit", {}).values())
    return dict(
        targets=len(trials),
        visible_pairs=sum(dispositions.values()),
        dispositions=dict(dispositions),
        candidate_pairs=sum(len(t.get("candidate_ids", t["train_ids"])) for t in trials),
        held_source_pairs=sum(len(t.get("held_sources", {})) for t in trials),
        fitted_pairs=sum(len(t["train_ids"]) for t in trials),
        veto_pairs=sum(len(t["blocked_by"]) for t in trials),
        dependency_pairs=sum(len(_dependencies(t)) for t in trials),
        fit_status=dict(Counter(t["fit_status"] for t in trials if "fit_status" in t)),
        abstentions=dict(Counter(t["abstention"] for t in trials if t.get("abstention"))),
    )


def _history_only(archive, trials):
    """Expose just enough for the auditor to bind costs, never another scored trial."""
    ids = {key for row in trials for key in _dependencies(row)} - {row["id"] for row in trials}
    sources = [row for row in archive if row["id"] in ids]
    require(len(sources) == len(ids), "unbound historical dependency")
    costs = {
        row["id"]: dict(
            id=row["id"],
            date=row["date"],
            available=row["available"],
            review_by=row["review_by"],
            sha256=row["sha256"],
            cost=_measured_cost(row["record"]),
        )
        for row in sources
    }
    return sources, costs


def _budget(trials, bundle, limit, threshold, history_only):
    """Audit the common opportunity prefix, never give predictors a target price or label."""
    entries = {e["experiment_id"]: e for e in bundle["entries"]} if bundle else {}
    spent = 0
    charged, history_charges, target_charges = {}, {}, {}
    first_use = {}
    unpaid = []
    shortfall = None
    stop = "end_of_history" if trials else "no_joint_history"
    for row in trials:
        if spent == limit:
            stop = "budget_exhausted"
            break
        # Stage a target and any first-use leases together. A previously scored
        # target is already paid. Never charge for a partially affordable group.
        new_ids = sorted(_dependencies(row).difference(charged))
        require(all(k in history_only for k in new_ids), "out-of-order transfer history")
        additional = {k: _card_ns(history_only[k], entries) for k in new_ids}
        unpaid = [k for k, ticks in additional.items() if ticks is None]
        if unpaid:
            stop = "unpaid_history"
            break
        ns = _card_ns(row, entries)
        if ns is None:
            stop = "missing_reviewed_reservation"
            break
        needed = ns + sum(additional.values())
        if needed > limit - spent:
            shortfall = needed - (limit - spent)
            stop = "insufficient_budget"
            break
        charged.update(additional)
        history_charges.update(additional)
        first_use.update(dict.fromkeys(new_ids, row["id"]))
        charged[row["id"]] = ns
        target_charges[row["id"]] = ns
        spent += needed
    prefix = trials[: len(target_charges)]
    paid_history = [history_only[key] for key in history_charges]
    strategies = {}
    for key in STRATEGIES:
        attempts = [t for t in prefix if t["attempts"][key]]
        strategies[key] = dict(
            **_strategy(prefix, key),
            **_attempt_costs(attempts, key, target_charges, threshold, details=True),
        )
    return dict(
        scope="Shared prefix including first-use history. Slices and attempts cover targets only.",
        limit_card_ns=limit,
        spent_card_ns=spent,
        remaining_card_ns=limit - spent,
        stop=stop,
        first_excluded=trials[len(prefix)]["id"] if len(prefix) < len(trials) else None,
        charged_card_ns=charged,
        history_card_ns=history_charges,
        history_first_used_by=first_use,
        target_spent_card_ns=sum(target_charges.values()),
        history_spent_card_ns=sum(history_charges.values()),
        shortfall_card_ns=shortfall,
        unpaid_history_ids=unpaid,
        targets=len(prefix),
        eligibility=_eligibility(prefix),
        onboarding_hours=_hours([*prefix, *paid_history]),
        history_onboarding_hours=_hours(paid_history),
        target_onboarding_hours=_hours(prefix),
        strategies=strategies,
        review_comparison=_review_comparison(prefix, charged=target_charges, threshold=threshold),
        common=_common(prefix),
        slices=slices.summarize(prefix, charged=target_charges, threshold=threshold),
        split_day=(
            prefix[-1]["date"]
            if prefix
            and len(prefix) < len(trials)
            and prefix[-1].get("date") is not None
            and prefix[-1]["date"] == trials[len(prefix)].get("date")
            else None
        ),
    )


def _forecast_view(row):
    """Expose the frozen decision only, without its label, prices or private journals."""
    selected = (
        "candidate_ids",
        "blocked_by",
        "target_vetoes",
        "exact_ids",
        "held_sources",
        "train_ids",
        "fit_status",
        "nearest_id",
        "predictions",
        "attempts",
        "abstention",
        "net_lower",
    )
    return dict(added=_added(row), **{k: row.get(k) for k in selected})


def _reforecast(conflict, prefix, archive, budget, reviews, predict):
    """Replay the first disrupted query, using only its direct, already paid inputs."""
    key = conflict["target"]
    target = next(t for t in prefix if t["id"] == key)
    day = target["date"]
    dependencies = _dependencies(target)
    missing = set(conflict["missing_sources"])
    through = set()
    for trial in prefix:
        through.add(trial["id"])
        if trial["id"] == key:
            break
    paid = through - {key}
    paid.update(k for k, first in budget["history_first_used_by"].items() if first in through)
    require(
        missing and missing <= dependencies <= paid <= budget["charged_card_ns"].keys(),
        "unpaid or unrelated conflict inputs",
    )
    inputs = [r for k, r in archive.items() if k in dependencies]
    require(
        len(inputs) == len(dependencies) and all(memory.known_before(r, day) for r in inputs),
        "unavailable conflict inputs",
    )
    result = dict(
        target=key,
        original=_forecast_view(target),
        alternative=None,
        recommendation_changed=None,
        counterfactual_gain=None,
        deployment_permitted=False,
    )
    # The shared budget was settled at report close. A later approval must
    # never silently remove a veto or change a prior on the original day.
    late = sorted(
        k for k in dependencies if not reviews[k]["reviewed_on"] < day <= reviews[k]["review_by"]
    )
    if late:
        return dict(result, status="cost_not_visible", unavailable_costs=late)
    query = archive[key]["record"]

    def rebuild(records):
        return _forecast_view(predict(records, day, query["protocol"], query["environment"]))

    if digest(rebuild(inputs)) != digest(result["original"]):
        return dict(result, status="baseline_mismatch")
    alternative = rebuild([r for r in inputs if r["id"] not in missing])
    result.update(
        status="replayed",
        alternative=alternative,
        recommendation_changed=(
            result["original"]["attempts"]["calibrated"] != alternative["attempts"]["calibrated"]
        ),
    )
    return result


def holdout(
    root=memory.ROOT,
    *,
    before=None,
    noise=0.1,
    cost=0.0,
    cases=None,
    accounting=None,
    runtime_reviews=None,
    budget_card_ns=None,
    audit_added_risk=False,
):
    """Use only evidence available strictly before each target experiment day."""
    require(
        evidence.positive(noise)
        and type(cost) in (float, int)
        and math.isfinite(cost)
        and cost >= 0,
        "invalid noise or cost",
    )
    require(
        budget_card_ns is None or (type(budget_card_ns) is int and budget_card_ns >= 0),
        "invalid card nanosecond budget",
    )
    require(
        type(audit_added_risk) is bool and (not audit_added_risk or budget_card_ns is not None),
        "added risk audit requires a common card budget",
    )
    cutoff = date.fromisoformat(before).isoformat() if before is not None else None
    root = Path(root).resolve()
    end = memory.report_day(cutoff)
    archive = transfer._history(root, cutoff, archive_at=end)
    history = [row for row in archive if row["review_by"] >= end.isoformat()]
    private = {digest(case): case for case in cases or []}

    def predict(records, day, protocol, environment):
        return _forecast(records, day, protocol, environment, private, noise, cost, runtime_reviews)

    trials = []
    for row in history:
        record = row["record"]
        earlier = [r for r in archive if memory.known_before(r, row["date"])]
        forecast = predict(earlier, row["date"], record["protocol"], record["environment"])
        sample = row["sample"]
        gain = sample["gain"] if sample["matched"] else None
        trials.append(
            dict(
                id=row["id"],
                date=row["date"],
                available=row["available"],
                sha256=row["sha256"],
                model=sample["target"]["model"],
                context=slices.describe(record),
                decision=row["decision"],
                gain=gain,
                **memory.gain_flags(row, sample, cost),
                errors={
                    k: abs(score - gain)
                    for k, score in forecast["predictions"].items()
                    if score is not None and gain is not None
                },
                cost=_measured_cost(record),
                **forecast,
            )
        )
    sources, history_only = _history_only(archive, trials)
    common = _common(trials)
    result = dict(
        schema="switch-joint-holdout/v1",
        status="comparable"
        if common["count"]
        else "no_common_labels"
        if trials
        else "no_joint_history",
        scope="Reviewed cross-model forecasts only. Window costs exclude setup, warmup and teardown.",
        negative_transfer_definition="Recommended transfer later rejected, unmatched or gain <= cost",
        error_scope="MAE on matched outcomes only. Common MAE requires all three forecasts.",
        before=cutoff,
        review_as_of=end.isoformat(),
        noise=noise,
        gain_cost_threshold=cost,
        targets=len(trials),
        eligibility=_eligibility(trials),
        strategies={k: _strategy(trials, k) for k in STRATEGIES},
        review_comparison=_review_comparison(trials),
        slices=slices.summarize(trials, threshold=cost),
        common=common,
        trials=trials,
        history_only=history_only,
        deployment_permitted=False,
    )
    if accounting is not None:
        if budget_card_ns is not None:
            accounting = _load(accounting)  # One file snapshot for verification and exact ticks.
        # One audit across both sets catches duplicate leases and overlapping
        # author time. Only dependencies actually used may join from the archive.
        result["accounting"] = accounting_log.attach(
            [*history, *sources], [*trials, *history_only.values()], accounting, before=cutoff
        )
    if budget_card_ns is not None:
        result["budget"] = _budget(trials, accounting, budget_card_ns, cost, history_only)
        if audit_added_risk:
            import switch_transfer_risk

            budget = result["budget"]
            prefix = trials[: budget["targets"]]
            index = {r["id"]: r for r in archive}
            reviews = accounting["reviews"] if accounting else {}
            budget["added_risk"] = switch_transfer_risk.audit(
                [t for t in prefix if _added(t)],
                index,
                reviews,
                budget["charged_card_ns"],
                {t["id"]: _dependencies(t) for t in prefix},
                reforecast=lambda conflict: _reforecast(
                    conflict, prefix, index, budget, reviews, predict
                ),
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=memory.ROOT)
    parser.add_argument(
        "--runtime-reviews", type=Path, help="Private runtime compatibility reviews"
    )
    parser.add_argument("--accounting", type=Path, help="Private reviewed cost bundle")
    parser.add_argument("--budget-card-ns", type=int, help="Common evaluation budget in card ns")
    parser.add_argument(
        "--audit-added-risk",
        action="store_true",
        help="Replay historical cost warnings on the same paid prefix without changing ranking",
    )
    parser.add_argument(
        "--before", help="Exclude experiments and reviews on or after this day (YYYY-MM-DD)"
    )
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
        budget_card_ns=args.budget_card_ns,
        audit_added_risk=args.audit_added_risk,
        runtime_reviews=(
            json.loads(
                args.runtime_reviews.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique
            )
            if args.runtime_reviews
            else None
        ),
    )
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
