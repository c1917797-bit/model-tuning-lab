"""Bind complete switch-validation costs to screen candidates and replay usage prefixes."""

import argparse
from datetime import date
import json
from pathlib import Path
import time

import switch_query_rewrite as workload
import switch_reprofile_recovery as recovery
import switch_rewrite_cost as cost
import switch_rewrite_cutoff as cutoff
import switch_rewrite_abort as abort
import switch_rewrite_metrics as metrics
import switch_rewrite_preflight as prep
import switch_rewrite_usage as usage
import switch_rewrite_variance as variance
import switch_rewrite_separation as separation
import switch_rewrite_task as task
import switch_screen_prefix as funding
from switch_screen_budget import terminal_ns
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha

SCHEMA = "switch-rewrite-reserves/v1"
PIN = "rewrite_reserves_sha256"
STEPS = (
    ("front", "batches"),
    ("front", "coverage"),
    ("comparison", "batches"),
    ("comparison", "coverage"),
)


def section_costs(bill):
    """Extract the four ordered charges only after the task ledger reconciles."""
    steps = bill["cost_variance"]["steps"]
    return dict(
        closed_ns=[s["summary"]["actual_ns"] for s in steps if s["summary"] is not None],
        failed_ns=[s["failure_ns"] for s in steps],
        other_ns=bill["task"]["charged_ns"] - bill["paid_ns"],
    )


def _amounts(report):
    return [report["stage_ns"][stage][part] for stage, part in STEPS]


def _concurrent(plan):
    profile = plan["preflight"]["profiles"]["new"]
    if "concurrent_validation" not in profile or "control_study" in profile:
        return {}
    from switch_rewrite_concurrent import commitment

    return commitment(plan)


def _service_fields(row):
    return {k: row[k] for k in ("concurrent_reserve_ns", "concurrent_review_sha256") if k in row}


def _quote(plan, price, report):
    p = plan["preflight"]
    case, cfg = prep._layout(p["profiles"], "new_optimized")
    arm = plan["arms"]["new_optimized"]
    if "operator_sha256" in arm:
        require(bound_sha(arm["operator_sha256"]), "invalid treatment archive")
        cfg = dict(cfg, operator_sha256=arm["operator_sha256"])
    stages = report["stage_ns"]
    return digest(cfg), dict(
        plan_sha256=digest(plan),
        price_sha256=digest(price),
        total_ns=report["total_ns"],
        front_ns=sum(stages["front"].values()),
        comparison_ns=sum(stages["comparison"].values()),
        engine_inputs_checked=p["engine_inputs_checked"],
        settings_sha256=p["settings_sha256"]["new_optimized"],
        chunked_prefill=case.get("chunked_prefill", True),
        **_concurrent(plan),
    )


def control_pin(plan):
    """Compare native runs across separately priced profiling and performance plans."""
    pre = plan["preflight"]
    return digest(
        [
            {k: v for k, v in plan.items() if k not in ("arms", "preflight")},
            plan["arms"][metrics.CONTROL],
            pre["settings_sha256"][metrics.CONTROL],
            pre["profiles"]["new"],
            pre["tokens"]["new"],
            (pre["manifests"] or {}).get("target"),
        ]
    )


def _common(plan, price):
    """Only the optimized execution may vary between candidate quotes."""
    pre = plan["preflight"]
    shared = {k: v for k, v in plan.items() if k not in ("arms", "preflight")}
    controls = [
        (plan["arms"][name], pre["settings_sha256"][name], price["arms"][name])
        for name in (metrics.CONTROL, metrics.INCUMBENT)
    ]
    return digest(
        [
            shared,
            controls,
            pre["tokens"],
            pre["manifests"],
            pre["profiles"]["new"],
            pre["profiles"]["old"],
            pre["profiles"].get("auxiliary_layouts"),
        ]
    )


def _review(entries):
    require(type(entries) is list and 1 <= len(entries) <= 129, "need one to 129 priced candidates")
    shared = None
    quotes, amounts = {}, {}
    runtimes = set()
    for entry in entries:
        require(type(entry) is dict and entry.keys() == {"plan", "price"}, "invalid price entry")
        plan, price = entry["plan"], entry["price"]
        workload.check(plan)
        report = cost.estimate(plan, price)
        key, quote = _quote(plan, price, report)
        common = _common(plan, price)
        runtime = plan["arms"][metrics.CANDIDATE]["runtime_sha256"]
        require(key not in quotes and runtime not in runtimes, "duplicate candidate or runtime")
        require(shared is None or shared == common, "different controls, checkpoint or workload")
        shared = common
        quotes[key] = quote
        amounts[key] = _amounts(report)
        runtimes.add(runtime)
    return quotes, amounts


def book(entries, *, reviews=None, before=None, reserve_history=False):
    require(type(reserve_history) is bool, "invalid reserve mode")
    if reserve_history:
        require(
            before is not None and cutoff._day(before) <= date.today().isoformat(),
            "history reserve requires a non-future --before day",
        )
    reviews = cutoff.visible(reviews, before=before)
    quotes, amounts = _review(entries)
    result = dict(
        schema=SCHEMA,
        entries=entries,
        quotes=quotes,
        scripts={
            n: script_id("switch_" + n + ".py")
            for n in (
                "query_rewrite",
                "rewrite_dataset",
                "rewrite_capture",
                "rewrite_metrics",
                "pair_risk",
                "rewrite_cost",
                "rewrite_budget",
                "rewrite_variance",
                "rewrite_usage",
                "rewrite_abort",
                "rewrite_separation",
                "rewrite_task",
                "rewrite_clock",
                "task_timeline",
                "screen_prefix",
                "screen_reprofile",
                "reprofile_recovery",
                "reprofile_incident",
                "reprofile",
                "screen_risk",
                "screen_leases",
                "screen_budget",
                "screen_usage",
                "planner",
                "traffic",
            )
        }
        | {"task_cost": script_id("task_cost.py")},
    )
    if reviews is not None:
        import switch_rewrite_history as history

        for name in ("rewrite_history", "rewrite_cutoff", "rewrite_quality", "quality_pairs"):
            result["scripts"][name] = script_id("switch_" + name + ".py")
        result["reviews"] = reviews
        result["recall"] = history.recall(reviews, quotes, entries)
        if reserve_history:
            result["reserve_before"] = before
            for key, quote in quotes.items():
                history.protect(quote, amounts[key], reviews)
    return result


def _rebuild(data):
    return book(
        data["entries"],
        reviews=data.get("reviews"),
        before=data.get("reserve_before"),
        reserve_history="reserve_before" in data,
    )


def attach(case, policy, items, data, *, before=None):
    """Re-price a private book. Only small summaries appear in public decisions."""
    require("hypic_replay" not in case, "HYPIC diagnostics cannot reserve query_rewrite trials")
    require(
        isinstance(data, dict)
        and PIN in case
        and digest(data) == case[PIN]
        and isinstance(case.get("price"), dict),
        "missing or different rewrite reservation",
    )
    checked = _rebuild(data)
    require(digest(checked) == case[PIN], "rewrite prices or code changed")
    if "reserve_before" in checked and before is not None:
        require(checked["reserve_before"] <= cutoff._day(before), "reserve after holdout")
    require(
        "reviews" not in checked or policy["scope"] == "offline",
        "fixed-batch recall is limited to offline planning",
    )
    for entry in data["entries"]:
        plan = entry["plan"]
        p = plan["preflight"]
        profiles = p["profiles"]
        if "concurrent_validation" in case or "concurrent_validation" in profiles["new"]:
            require(
                "concurrent_validation" in case
                and "concurrent_validation" in profiles["new"]
                and "control_study" not in profiles["new"]
                and digest(case["concurrent_validation"])
                == digest(profiles["new"]["concurrent_validation"]),
                "missing or different concurrent validation contract",
            )
        if "traffic" in profiles["new"] or (
            "traffic" in case and "checkpoints" in case and p["engine_inputs_checked"]
        ):
            prep.capacity.same_screen(case, profiles["new"])
        ctrl, base = prep._layout(profiles, metrics.CONTROL)
        new, cfg = prep._layout(profiles, metrics.CANDIDATE)
        tag = plan["arms"][metrics.CANDIDATE].get("operator_sha256")
        key = digest(dict(cfg, operator_sha256=tag) if tag else cfg)
        require(
            key in items
            and digest(items[key]["settings"]) == key
            and digest(base) == digest(case["baseline"]),
            "unexpected candidate or different baseline",
        )
        model = case["model"]
        require(
            all(digest(v) == digest(new["model"].get(k)) for k, v in model.items())
            and all(digest(new[k]) == digest(case[k]) for k in ("hardware", "limits"))
            and new.get("chunked_prefill", True)
            == ctrl.get("chunked_prefill", True)
            == case.get("chunked_prefill", True),
            "different target, topology constraints or chunk mode",
        )
        if "checkpoints" in case:
            for role, name in (("source", metrics.INCUMBENT), ("target", metrics.CONTROL)):
                pin = case["checkpoints"][role]
                arm = plan["arms"][name]
                require(
                    pin["weights_sha256"] == arm["model_sha256"]
                    and pin["tokenizer_bundle_sha256"] == arm["tokenizer_sha256"]
                    and (
                        p["manifests"] is None
                        or pin["manifest_sha256"] == digest(p["manifests"][role])
                    ),
                    "reservation checkpoint mismatch",
                )
        if policy["scope"] == "service":
            require(
                "checkpoints" in case
                and p["engine_inputs_checked"]
                and plan["arms"][metrics.CONTROL]["runtime_sha256"] == policy["runtime_sha256"],
                "service screening requires matched complete checkpoints",
            )
        items[key]["rewrite_reserve"] = checked["quotes"][key]
    return checked.get("recall")


def _handoff(result, plan, price, report, limit_ns, prior=None):
    """Cross-check a replayed joint decision. This does not authenticate its origin."""
    # Older screens identify a configuration by its settings alone. The fixed
    # query_rewrite protocol cannot reproduce a separate cache implementation.
    require(
        all("hypic_replay_sha256" not in request for request in result["requests"])
        and all("replay_mix" not in row for row in result["observations"]),
        "HYPIC diagnostics cannot be handed off as query_rewrite screens",
    )
    key, quote = _quote(plan, price, report)
    service = _service_fields(quote)
    if prior is not None:
        frozen = prior.quotes.get(key)
        require(
            frozen is not None
            and frozen["plan_sha256"] == quote["plan_sha256"]
            and frozen["price_sha256"] == quote["price_sha256"]
            and digest(_service_fields(frozen)) == digest(service),
            "different historical plan or price at handoff",
        )
        quote = frozen
    step = result["decision"]
    budget = step["screen_budget"]
    rows = result["observations"]
    require(
        step["action"] == "screening_pass"
        and budget["rewrite_reserved"] is True
        and len(rows) == len(result["requests"]) == len(budget["screen_charges_ns"]) > 0
        and rows[-1]["screening_pass"] is True
        and not any(r["hard_failures"] for r in rows)
        and key
        == result["best_screened"]
        == rows[-1]["candidate"]
        == result["requests"][-1]["candidate"]
        and key == digest(result["requests"][-1]["treatment"])
        and budget["screen_charges_ns"] == [r["screen_usage"]["charged_ns"] for r in rows]
        and budget["spent_ns"] == sum(budget["screen_charges_ns"])
        and budget["remaining_ns"] == funding.handoff(result, budget) == limit_ns
        and terminal_ns(quote) <= limit_ns
        and digest(step["rewrite_validation"])
        == digest(dict(quote, candidate=key, available_ns=limit_ns, deficit_ns=0)),
        "screen handoff differs from candidate, price or remaining budget",
    )
    return service


def _continue_account(old, current):
    """Cross-check a separately retained private account, including unchanged ledgers."""
    for k in ("schema", "plan_sha256", "price_sha256", "decision_sha256", "limit_ns", "scope"):
        require(digest(old[k]) == digest(current[k]), "different budget, decision or plan")
    require(
        digest(_service_fields(old)) == digest(_service_fields(current)),
        "different prior concurrent validation reserve or review",
    )
    require(
        old["separation"]["diagnostic_sha256"] == current["separation"]["diagnostic_sha256"],
        "different previous diagnostic",
    )
    if separation.REVIEW_PIN in old["separation"]:
        separation.check_review_pin(current["separation"], old["separation"][separation.REVIEW_PIN])
    for name, pin in (("usage", "ledger_sha256"), ("failures", "failures_sha256")):
        before, now = old.get(name), current[name]
        if before is not None:
            require(
                now is not None
                and before[pin] in (now[pin], now["previous_sha256"])
                and before["total_ns"] <= now["total_ns"],
                "lost previous closed ledger",
            )
    require(old["paid_ns"] <= current["paid_ns"], "decreasing cumulative cost")
    return current["paid_ns"] - old["paid_ns"]


def _prior_executions(decision, reserves):
    if decision is None:
        require(reserves is None, "history without a screening decision")
        return None
    recall = decision["decision"].get("rewrite_recall")
    pins = [r.get("rewrite_history_sha256") for r in decision["requests"]]
    if recall is None:
        require(reserves is None and all(p is None for p in pins), "unbound screening history")
        return None
    from switch_rewrite_history import PriorExecutions

    require(type(reserves) is dict and "reviews" in reserves, "need the private history reserves")
    checked = _rebuild(reserves)
    pin = digest(checked)
    key = decision["best_screened"]
    require(
        digest(reserves) == pin
        and pins
        and all(p == pin for p in pins)
        and digest(recall) == digest(checked["recall"])
        and key in checked["quotes"]
        and key not in recall["held"]
        and checked["quotes"][key]["plan_sha256"]
        == decision["decision"]["rewrite_validation"]["plan_sha256"],
        "different prior executions or ineligible winner",
    )
    return PriorExecutions(checked)


def _not_before_ns(manifest, failures, screen_ledger, diagnostic):
    """Earliest next start on the monotonic clock already checked by task.reconcile."""
    # A closed lease may touch its successor. A review must strictly precede it.
    earliest = max((lease["end_ns"] for lease in manifest["leases"]), default=0)
    if failures and failures["reviews"]:
        earliest = max(earliest, failures["reviews"][-1]["reviewed_ns"] + 1)
    if screen_ledger is not None:
        earliest = max(earliest, recovery.cursor(screen_ledger["leases"][-1]))
    if diagnostic and diagnostic.get("reviewed_ns") is not None:
        earliest = max(earliest, diagnostic["reviewed_ns"] + 1)
    return earliest


def account(
    plan,
    price,
    limit_ns,
    *,
    receipts=(),
    ledger=None,
    previous=None,
    decision=None,
    failures=None,
    previous_failures=None,
    previous_account=None,
    diagnostic=None,
    diagnostic_sha256=None,
    diagnostic_model=None,
    task_manifest=None,
    task_sha256=None,
    screen_ledger=None,
    task_journal=None,
    task_clock=None,
    task_clock_sha256=None,
    history_reserves=None,
    _blocked=None,
    _admission=None,
):
    """Value the paid prefix and reserve all remaining legs before the next start."""
    require(
        type(limit_ns) is int and limit_ns >= 0, "nonnegative budget in card nanoseconds required"
    )
    require(
        type(receipts) in (tuple, list)
        and len(receipts) <= 4
        and bool(receipts) == (ledger is not None)
        and (previous is None or len(receipts) >= 2),
        "require complete ordered receipts and closed leases",
    )
    workload.check(plan)
    control_only = "control_study" in plan.get("preflight", {}).get("profiles", {}).get("new", {})
    if control_only:
        import switch_ascend_control_cost as control

        require(
            len(receipts) <= 2
            and decision is None
            and history_reserves is None
            and screen_ledger is None
            and diagnostic is None
            and failures is None,
            "a control study only funds two standalone sections",
        )
        quote = control.estimate(plan, price)
    else:
        quote = cost.estimate(plan, price)
    prior = _prior_executions(decision, history_reserves)
    service = (
        _handoff(decision, plan, price, quote, limit_ns, prior)
        if decision is not None
        else _concurrent(plan)
    )
    prefix = list(receipts)
    used = usage.verify(plan, prefix, ledger, previous=previous) if prefix else None
    require(failures is not None or previous_failures is None, "missing cumulative failure ledger")
    failed = (
        abort._verified(plan, prefix, ledger, failures, used, previous=previous_failures)
        if failures is not None
        else None
    )
    inventory = {}
    cross = separation.audit(
        plan,
        prefix,
        ledger,
        failures,
        decision,
        diagnostic,
        diagnostic_sha256,
        diagnostic_model,
        blocked=_blocked,
        inventory=inventory,
        check_groups=prior is not None,
    )
    floors = {}
    if prior is not None:
        prior.audit(inventory)
        floors = cutoff.releases(history_reserves["reviews"])
        cutoff.check_starts(floors, inventory["formal"].leases)
        if _admission is not None:
            # Keep reviewed fingerprints private and separate from raw blocked IDs.
            _admission["previous_runs"] = prior
    closed = used["total_ns"] if used else 0
    lost = failed["total_ns"] if failed else 0
    paid = closed + lost
    reasons = []
    if failed and failed["pending_review"]:
        reasons.append("failure_review")
    # One shared replay catches drift across widths and receipts. Performance
    # regression alone still requires the 37-row tail before rejecting the switch.
    checks = used["section_checks"] if used else []
    primary = checks[0]["front_gate"] if checks else None
    if any(not c["output_consistent"] or not c["all_nonempty_stops"] for c in checks):
        reasons.append("invalid_outputs")
    if len(checks) >= 2 and not primary:
        reasons.append("front_failed")
    amounts = _amounts(quote)
    n = len(prefix)
    # These sessions are separately approved and settled. No fixed-width receipt
    # can discharge them, even after the final coverage section has been paid.
    future = sum(amounts[n:]) + service.get("concurrent_reserve_ns", 0)
    gap = max(0, paid + future - limit_ns)
    if gap:
        reasons.append("budget")
    if not plan["preflight"]["engine_inputs_checked"]:
        reasons.append("diagnostic_only")
    result = dict(
        schema="switch-rewrite-budget/v1",
        plan_sha256=digest(plan),
        decision_sha256=digest(decision) if decision is not None else None,
        price_sha256=digest(price),
        scope=plan["scope"],
        separation=cross,
        unit="card_ns",
        limit_ns=limit_ns,
        completed_ns=closed,
        failure_ns=lost,
        failure_count=failed["failure_count"] if failed else 0,
        retry_authorized=False,
        paid_ns=paid,
        remaining_ns=max(0, limit_ns - paid),
        planned_prefix_ns=sum(amounts[:n]),
        delta_ns=paid - sum(amounts[:n]),
        cost_variance=variance.audit(quote, used, failed),
        outstanding_ns=future,
        **service,
        shortfall_ns=gap,
        overrun_ns=max(0, paid - limit_ns),
        fits_full_protocol=gap == 0,
        completed_sections=n,
        next_section=list(STEPS[n]) if n < 4 else None,
        next_section_ns=amounts[n] if n < 4 else 0,
        primary_gate=primary,
        reasons=list(dict.fromkeys(reasons)),
        quote=quote,
        usage=used,
        failures=failed,
        device_requested=False,
        deployment_permitted=False,
        service_evidence=False,
        quality_evidence=False,
    )
    # A legacy handoff had no settled screen leases at ranking time. Recheck
    # releases and interrupted attempts once their original register is bound.
    task_proofs = set() if prior is not None else _blocked
    allocation = task.reconcile(
        plan,
        result,
        amounts,
        inventory,
        task_manifest=task_manifest,
        task_sha256=task_sha256,
        screen_ledger=screen_ledger,
        decision=decision,
        ledger=ledger,
        failures=failures,
        previous_account=previous_account,
        blocked=task_proofs,
    )
    if prior is not None and allocation is not None:
        prior.check(task_proofs)
        cutoff.check_starts(floors, task_manifest["leases"], clock=task_manifest["clock_sha256"])
        if _blocked is not None:
            _blocked.update(task_proofs)
    result["task"] = allocation
    timeline_inputs = (task_journal, task_clock, task_clock_sha256)
    if any(value is not None for value in timeline_inputs):
        import switch_task_timeline

        require(
            allocation is not None and all(value is not None for value in timeline_inputs),
            "need task journal, pinned clock and pinned manifest",
        )
        timeline = switch_task_timeline.verify(task_manifest, *timeline_inputs)
        require(timeline["actual_ns"] == allocation["actual_ns"], "different timeline usage")
        allocation["timeline"] = timeline
        if n < 4:
            allocation["reasons"].append("task_closed")
    if previous_account is not None:
        old_timeline = (previous_account.get("task") or {}).get("timeline")
        if old_timeline is not None:
            require(
                allocation is not None
                and digest(allocation.get("timeline")) == digest(old_timeline),
                "missing or changed closed task timeline",
            )
    result["benchmark_shortfall_ns"] = gap
    result["benchmark_fits"] = gap == 0
    if allocation is not None:
        result["reasons"].extend(allocation["reasons"])
        result["shortfall_ns"] = max(
            gap,
            allocation["shortfall_ns"],
            allocation["prior_shortfall_ns"],
            allocation["diagnostic_shortfall_ns"],
        )
        result["fits_full_protocol"] = result["shortfall_ns"] == 0
    elif plan["scope"] == "offline_engine":
        result["reasons"].append("task_unverified")
        result["fits_full_protocol"] = False
    if control_only and n == 2:
        result.update(next_section=None, next_section_ns=0)
        result["reasons"].append("control_complete")
    result["eligible_for_review"] = n < 4 and not result["reasons"]
    if previous_account is not None:
        result["incremental_paid_ns"] = _continue_account(previous_account, result)
        result["previous_account_sha256"] = digest(previous_account)
    if _admission is not None and allocation is not None:
        _admission["not_before_ns"] = max(
            floors.get(task_manifest["clock_sha256"], 0),
            _not_before_ns(task_manifest, failures, screen_ledger, inventory["diagnostic"]),
        )
    return result


def collect_next(
    plan,
    price,
    limit_ns,
    activate,
    *,
    receipts=(),
    ledger=None,
    previous=None,
    decision=None,
    failures=None,
    previous_failures=None,
    previous_account=None,
    diagnostic=None,
    diagnostic_sha256=None,
    diagnostic_model=None,
    task_manifest=None,
    task_sha256=None,
    screen_ledger=None,
    history_reserves=None,
    timeout_s=120,
):
    """Caller owns authorization, same-clock lease enforcement and deadlines."""
    blocked = set()
    admission = {}
    result = account(
        plan,
        price,
        limit_ns,
        receipts=receipts,
        ledger=ledger,
        previous=previous,
        decision=decision,
        failures=failures,
        previous_failures=previous_failures,
        previous_account=previous_account,
        diagnostic=diagnostic,
        diagnostic_sha256=diagnostic_sha256,
        diagnostic_model=diagnostic_model,
        task_manifest=task_manifest,
        task_sha256=task_sha256,
        screen_ledger=screen_ledger,
        history_reserves=history_reserves,
        _blocked=blocked,
        _admission=admission,
    )
    require(result["eligible_for_review"], "no affordable validated rewrite continuation")
    # Live dispatch only. A receipt can predate its release or a later failed
    # attempt. Never infer the next admissible start from its final token.
    now = time.perf_counter_ns()
    require(
        "not_before_ns" in admission and usage._number(now) and now >= admission["not_before_ns"],
        "collector clock precedes a task release or completed review",
    )
    prior = dict(prior=receipts[0], prior_coverage=receipts[1]) if len(receipts) >= 2 else {}
    return workload.collect(
        plan,
        activate,
        section=result["next_section"][1],
        main=receipts[-1] if len(receipts) in (1, 3) else None,
        timeout_s=timeout_s,
        blocked=blocked,
        _previous_runs=admission.get("previous_runs"),
        **prior,
    )


def main(argv):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    pack = sub.add_parser("reserves")
    pack.add_argument("--before", help="use only observations already reviewed before YYYY-MM-DD")
    pack.add_argument(
        "--reserve-history",
        action="store_true",
        help="reserve the peak reviewed prefix plus remaining quotes for the exact plan (--before)",
    )
    pack.add_argument(
        "--quality",
        type=Path,
        action="append",
        default=[],
        help="private proof from joint rewrite quality-replay, once per veto",
    )
    pack.add_argument(
        "--entry", action="append", nargs=2, type=Path, required=True, metavar=("CHECKED", "PRICE")
    )
    pack.add_argument(
        "--history",
        action="append",
        nargs=3,
        metavar=("OBSERVATION", "REVIEW", "REVIEW_SHA256"),
        help="recall an independently reviewed fixed-batch result before screening",
    )
    pack.add_argument("--out", type=Path, required=True)
    bill = sub.add_parser("budget")
    bill.add_argument("plan", type=Path)
    bill.add_argument("price", type=Path)
    bill.add_argument("--limit-ns", type=int, required=True)
    bill.add_argument("--receipt", type=Path, action="append", default=[])
    bill.add_argument("--ledger", type=Path)
    bill.add_argument("--previous", type=Path)
    bill.add_argument("--decision", type=Path)
    bill.add_argument("--failures", type=Path)
    bill.add_argument("--previous-failures", type=Path)
    bill.add_argument("--previous-account", type=Path)
    bill.add_argument("--diagnostic", type=Path)
    bill.add_argument("--diagnostic-sha256")
    bill.add_argument("--diagnostic-model", type=Path)
    task.arguments(bill)
    bill.add_argument("--out", type=Path, required=True)
    args = cli.parse_args(argv)
    read = workload._load
    if args.action == "reserves":
        reviews = None
        if args.history:
            reviews = [
                dict(observation=read(src), review=read(review), review_sha256=pin)
                for src, review, pin in args.history
            ]
        if args.quality:
            proofs = [read(path) for path in args.quality]
            by_pin = {digest(item): item for item in proofs}
            require(len(by_pin) == len(proofs), "duplicate quality proof")
            matched = set()
            for entry in reviews or []:
                pin = entry["review"]["quality_rejection_sha256"]
                if pin in by_pin:
                    entry["quality"] = by_pin[pin]
                    matched.add(pin)
            require(matched == by_pin.keys(), "quality proof has no corresponding review")
        data = book(
            [dict(plan=read(p), price=read(r)) for p, r in args.entry],
            reviews=reviews,
            before=args.before,
            reserve_history=args.reserve_history,
        )
        brief = {PIN: digest(data), "quotes": data["quotes"]}
        if "recall" in data:
            brief["recall"] = data["recall"]
    else:
        data = account(
            read(args.plan),
            read(args.price),
            args.limit_ns,
            receipts=[read(r) for r in args.receipt],
            ledger=read(args.ledger) if args.ledger else None,
            previous=read(args.previous) if args.previous else None,
            decision=read(args.decision) if args.decision else None,
            failures=read(args.failures) if args.failures else None,
            previous_failures=read(args.previous_failures) if args.previous_failures else None,
            previous_account=read(args.previous_account) if args.previous_account else None,
            diagnostic=args.diagnostic,
            diagnostic_sha256=args.diagnostic_sha256,
            diagnostic_model=args.diagnostic_model,
            **task.inputs(args, read),
        )
        brief = {k: v for k, v in data.items() if k not in ("quote", "usage", "failures")}
        brief["account_sha256"] = digest(data)
    with args.out.open("x", encoding="utf-8") as dst:
        json.dump(data, dst, indent=2, allow_nan=False)
    print(json.dumps(brief, indent=2, allow_nan=False))
