"""Reconcile a separately pinned allocation register with local receipt replays."""

from pathlib import Path

import switch_rewrite_separation as separation
import switch_rewrite_usage as usage
import switch_screen_prefix as funding
import switch_reprofile_recovery as recovery
from switch_trial import digest, require
from switch_tuning import bound_sha

SCHEMA = "switch-rewrite-task/v1"
_HEADER = (
    "schema allocation_sha256 plan_sha256 price_sha256 hardware_sha256 clock_sha256 "
    "limit_ns benchmark_limit_ns decision_sha256 screen_ledger_sha256 diagnostic_sha256"
)
_SLOT = "lease_sha256 release_sha256 start_ns end_ns devices"


def arguments(parser):
    parser.add_argument("--history-reserves", type=Path)
    parser.add_argument("--task-manifest", type=Path)
    parser.add_argument("--task-sha256")
    parser.add_argument("--screen-ledger", type=Path)
    parser.add_argument("--task-journal", type=Path)
    parser.add_argument("--task-clock", type=Path)
    parser.add_argument("--task-clock-sha256")


def inputs(args, read):
    events = None
    fields = (args.task_journal, args.task_clock, args.task_clock_sha256)
    if any(v is not None for v in fields):
        import json
        from switch_query_rewrite import _unique

        require(
            all(fields) and args.task_manifest and args.task_sha256,
            "need task journal, pinned clock and pinned manifest",
        )
        with args.task_journal.open(encoding="utf-8") as src:
            events = [json.loads(line, object_pairs_hook=_unique) for line in src]
    return dict(
        history_reserves=read(args.history_reserves) if args.history_reserves else None,
        task_manifest=read(args.task_manifest) if args.task_manifest else None,
        task_sha256=args.task_sha256,
        screen_ledger=read(args.screen_ledger) if args.screen_ledger else None,
        task_journal=events,
        task_clock=read(args.task_clock) if args.task_clock else None,
        task_clock_sha256=args.task_clock_sha256,
    )


def _pin(data):
    return None if data is None else digest(data)


def _check(plan, bill, manifest, pin, screen_ledger):
    require(
        type(manifest) is dict and bound_sha(pin) and digest(manifest) == pin,
        "need separately pinned task manifest",
    )
    review = bill["separation"].get(separation.REVIEW_PIN)
    usage._fields(
        manifest,
        _HEADER
        + " ledger_sha256 failures_sha256 leases screen_failures"
        + (" " + separation.REVIEW_PIN if separation.REVIEW_PIN in manifest else ""),
    )
    # Keep the attempt in the immutable scope. Its first independent review
    # may arrive later, but any existing review is pinned by _continue_account.
    header = {k: manifest[k] for k in _HEADER.split()}
    require(
        header["schema"] == SCHEMA
        and header["plan_sha256"] == digest(plan)
        and header["price_sha256"] == bill["price_sha256"]
        and header["hardware_sha256"] == plan["arms"]["new_native"]["hardware_sha256"]
        and bound_sha(header["clock_sha256"])
        and bound_sha(header["allocation_sha256"])
        and usage._number(header["limit_ns"])
        and header["limit_ns"] > 0
        and usage._number(header["benchmark_limit_ns"])
        and header["benchmark_limit_ns"] == bill["limit_ns"],
        "wrong task scope or limit",
    )
    require(
        header["decision_sha256"] == bill["decision_sha256"]
        and header["screen_ledger_sha256"] == _pin(screen_ledger)
        and (screen_ledger is None) == (bill["decision_sha256"] is None)
        and header["diagnostic_sha256"] == bill["separation"]["diagnostic_sha256"]
        and manifest["ledger_sha256"] == (bill["usage"] or {}).get("ledger_sha256")
        and manifest["failures_sha256"] == (bill["failures"] or {}).get("failures_sha256"),
        "missing or different task inputs",
    )
    separation.check_review_pin(manifest, review)
    require(
        type(manifest["leases"]) is list and type(manifest["screen_failures"]) is list,
        "missing task register",
    )
    return header


def _screen_interrupts(manifest, decision, screen_ledger, seen):
    """Charge independently reviewed interrupted starts, even if no sample was produced."""
    rows = []
    last = -1
    after = 0
    for attempt in manifest["screen_failures"]:
        require(type(attempt) is dict, "unbound interrupted screen")
        step = attempt.get("step")
        require(
            decision and usage._number(step) and last <= step < len(decision["requests"]),
            "unbound interrupted screen",
        )
        leases = screen_ledger["leases"]
        # A reviewed interruption may change the next candidate. Its original
        # request is sealed into the successful retry's funding prefix.
        request = decision["requests"][step]
        original = attempt.get("request_sha256") if funding.PREFIX in request else digest(request)
        if step:
            prior = leases[step - 1]
            after = max(after, recovery.cursor(prior))
        after = funding.interruption(attempt, step, original, after, seen)
        require(
            after <= leases[step]["start_ns"],
            "screen interruption must be released and reviewed before retry",
        )
        rows.append(
            dict(
                attempt,
                hardware_sha256=manifest["hardware_sha256"],
                clock_sha256=manifest["clock_sha256"],
            )
        )
        last = step
    return rows


def _register(manifest, sources, seen):
    expected = []
    by_purpose = {}
    for purpose, leases in sources.items():
        by_purpose[purpose] = 0
        for lease in leases:
            require(
                lease["clock_sha256"] == manifest["clock_sha256"]
                and lease["hardware_sha256"] == manifest["hardware_sha256"]
                and "release_sha256" in lease,
                "task clock, hardware or release mismatch",
            )
            row = {key: lease[key] for key in _SLOT.split()}
            expected.append(dict(row, purpose=purpose))
            by_purpose[purpose] += (row["end_ns"] - row["start_ns"]) * row["devices"]
    expected.sort(key=lambda r: r["start_ns"])
    require(digest(expected) == digest(manifest["leases"]), "omitted, changed or extra task lease")
    cursor = 0
    formal = False
    for row in expected:
        require(row["start_ns"] >= cursor, "overlapping task leases")
        cursor = row["end_ns"]
        if row["purpose"] in ("benchmark", "failure"):
            formal = True
        else:
            require(not formal, "preparation after formal measurement")
        for field in ("lease_sha256", "release_sha256"):
            usage._claim(seen, row[field])
    return by_purpose


def _history(previous, result, manifest):
    if previous is None:
        return
    old = previous.get("task")
    require(
        old is not None
        and old["scope_sha256"] == result["scope_sha256"]
        and old["lease_count"] <= result["lease_count"]
        and old["leases_sha256"] == digest(manifest["leases"][: old["lease_count"]])
        and old["charged_ns"] <= result["charged_ns"],
        "changed task scope or lease history",
    )
    result["incremental_charged_ns"] = result["charged_ns"] - old["charged_ns"]


def _prefix(bill, amounts, capacity, *, validation=None):
    # A cheap completed run must not erase a shortfall at its admission time.
    capacity -= bill.get("concurrent_reserve_ns", 0)
    # A legacy screen may settle above its provisional debit. Retain the
    # original fixed-width history peak in addition to the service commitment.
    peak = validation["total_ns"] if validation and "history_reserve" in validation else 0
    deficit = max(0, peak - capacity) if peak else 0
    paid = 0
    attempts = (bill["failures"] or {}).get("attempts", ())
    for i, row in enumerate((bill["usage"] or {}).get("receipts", ())):
        paid += sum(r["card_ns"] for r in attempts if r["step"] == i)
        deficit = max(deficit, paid + sum(amounts[i:]) - capacity)
        paid += row["card_ns"]
    return deficit


def reconcile(
    plan,
    bill,
    amounts,
    inventory,
    *,
    task_manifest,
    task_sha256,
    screen_ledger,
    decision,
    ledger,
    failures,
    previous_account,
    blocked,
):
    """Combine measured costs once. Screening quotes are already debited in the handoff."""
    m = task_manifest
    settled = decision is not None and "settlement" in decision["decision"]["screen_budget"]
    if m is None and task_sha256 is None and screen_ledger is None:
        require(not settled, "settled screen requires the pinned task manifest and screen ledger")
        require(
            previous_account is None or previous_account.get("task") is None,
            "missing previous task manifest",
        )
        return None
    h = _check(plan, bill, m, task_sha256, screen_ledger)
    profile, formal = inventory["profile"], inventory["formal"]
    seen = set(inventory["screens"])
    seen.update(profile.ids | formal.ids)
    for lease in [*profile.leases, *formal.leases]:
        seen.discard(lease["lease_sha256"])
        seen.discard(lease.get("release_sha256"))
    seen.update(
        v
        for k, v in h.items()
        if k.endswith("_sha256")
        and k not in ("allocation_sha256", "clock_sha256", "hardware_sha256")
        and v is not None
    )
    for value in (h["allocation_sha256"], h["clock_sha256"], h["hardware_sha256"]):
        usage._claim(seen, value)
    screen = separation.Executions()
    screen_charge = screen_spent = 0
    if decision is not None:
        import switch_screen_leases

        checked = switch_screen_leases.verify(plan, decision, screen_ledger, executions=screen)
        for lease in screen_ledger["leases"]:
            for proof in recovery.proofs(lease):
                usage._claim(seen, proof)
            if "reprofile" in lease:
                usage._claim(seen, lease["reprofile"]["after_profile_sha256"])
        screen.compare(profile)
        screen.compare(formal)
        after = recovery.cursor(screen_ledger["leases"][-1])
        require(
            all(lease["start_ns"] >= after for lease in formal.leases),
            "formal run precedes screen release or review",
        )
        require(not screen.ids.intersection(inventory["screens"]), "screen lease reuses sample")
        screen_charge = checked["charged_ns"]
        screen_spent = checked["total_ns"]
        bill["separation"]["screen_lease_verified"] = True
    interrupted = _screen_interrupts(m, decision, screen_ledger, seen)
    # Independent screens may precede a diagnostic. Once a failed pass releases
    # its lease, even a screen that later aborts must wait until after review.
    for lease in [*screen.leases, *interrupted]:
        require(
            all(
                lease["end_ns"] <= released or lease["start_ns"] > reviewed
                for released, reviewed in profile.review_windows
            ),
            "screen precedes diagnostic review",
        )
    if decision is not None and (
        decision.get(separation.PIN) is not None or (settled and m["diagnostic_sha256"] is not None)
    ):
        require(
            profile.windows
            and max(w[3] for w in profile.windows)
            <= min(lease["start_ns"] for lease in [*screen.leases, *interrupted]),
            "selected profile must precede screening",
        )
    actual = _register(
        m,
        dict(
            diagnostic=profile.leases,
            screen=screen.leases,
            screen_failure=interrupted,
            benchmark=(ledger or {}).get("leases", []),
            failure=[lease for a in (failures or {}).get("attempts", []) for lease in a["leases"]],
        ),
        seen,
    )
    if blocked is not None:
        blocked.update(seen)
    diag = inventory["diagnostic"] or dict(
        actual_ns=0, charged_ns=0, limit_ns=0, prefix_deficit_ns=0, pending_review=False
    )
    if diag.get("reviewed_ns") is not None:
        require(
            all(lease["start_ns"] > diag["reviewed_ns"] for lease in formal.leases),
            "formal run precedes diagnostic review",
        )
    require(
        actual["diagnostic"] == diag["actual_ns"]
        and diag["charged_ns"] >= diag["actual_ns"]
        and actual["screen"] == screen_spent
        and screen_charge >= screen_spent
        and actual["benchmark"] == bill["completed_ns"]
        and actual["failure"] == bill["failure_ns"],
        "unsettled or different task costs",
    )
    charged = dict(actual, diagnostic=diag["charged_ns"], screen=screen_charge)
    paid = sum(charged.values())
    overhead = paid - bill["paid_ns"]
    debited = 0 if decision is None else decision["decision"]["screen_budget"]["spent_ns"]
    if settled:
        funding.final_check(decision, m, screen_ledger["leases"], diag["charged_ns"])
        require(
            diag.get("reviewed_ns") is None
            or all(
                lease["start_ns"] > diag["reviewed_ns"] for lease in [*screen.leases, *interrupted]
            ),
            "screen precedes diagnostic review",
        )
        debited = screen_charge + actual["screen_failure"]
    extra = screen_charge - debited + actual["screen_failure"]
    require(extra >= 0, "screen charge below prior debit")
    usable = min(h["limit_ns"] - overhead, bill["limit_ns"] - extra)
    future = bill["outstanding_ns"]
    validation = decision["decision"]["rewrite_validation"] if decision is not None else {}
    prior = _prefix(bill, amounts, usable, validation=validation)
    gap = max(0, bill["paid_ns"] + future - usable)
    diagnostic_gap = max(diag["prefix_deficit_ns"], diag["charged_ns"] - diag["limit_ns"])
    flags = [
        code
        for code, flag in (
            ("task_budget", gap),
            ("previous_task_budget", prior),
            ("diagnostic_budget", diagnostic_gap),
            ("diagnostic_review", diag["pending_review"]),
        )
        if flag
    ]
    result = dict(
        schema="switch-rewrite-task-report/v1",
        manifest_sha256=task_sha256,
        scope_sha256=digest([h, m["screen_failures"]]),
        leases_sha256=digest(m["leases"]),
        lease_count=len(m["leases"]),
        unit="card_ns",
        limit_ns=h["limit_ns"],
        actual_ns=sum(actual.values()),
        actual_by_purpose_ns=actual,
        charged_ns=paid,
        charged_by_purpose_ns=charged,
        remaining_ns=max(0, h["limit_ns"] - paid),
        previously_debited_screen_ns=debited,
        additional_screen_ns=extra,
        outstanding_ns=future,
        available_for_benchmark_ns=max(
            0, usable - bill["paid_ns"] - bill.get("concurrent_reserve_ns", 0)
        ),
        shortfall_ns=gap,
        prior_shortfall_ns=prior,
        diagnostic_shortfall_ns=diagnostic_gap,
        total_overrun_ns=max(0, paid - h["limit_ns"]),
        fits_full_protocol=not (gap or prior or diagnostic_gap),
        reasons=flags,
        task_cost_evidence=False,
        device_requested=False,
        deployment_permitted=False,
    )
    _history(previous_account, result, m)
    return result
