"""Two independently authorized and settled fixed-batch sections for source selection."""

from copy import deepcopy
from pathlib import Path
import sys

import switch_ascend_control as control
import switch_ascend_control_cost as pricing
import switch_ascend_host as host
from switch_ascend_lease import _check, _private
import switch_large_cycle as cycle
import switch_rank_runtime
import switch_rewrite_budget as budget
from switch_trial import digest, require
from switch_tuning import bound_sha

SCHEMA = "switch-ascend-control-evidence/v1"


def _storage(folder, roots):
    out = Path(folder).absolute()
    require(
        out.resolve() == out
        and all(
            r.resolve() == r and r not in (out, *out.parents)
            for r in (*roots, budget.workload.ROOT)
        ),
        "need separate private control storage",
    )
    return out


def _on_device(record):
    return record["scope"] == "ascend"


class _Meter(host.Settlement):
    def authorize(self, req):
        require(
            req.get("purpose") == pricing.PURPOSE
            and req.get("action", "benchmark") == "benchmark"
            and req["section"] in [list(s) for s in budget.STEPS[:2]],
            "only source billing sections are authorized",
        )
        return super().authorize(req)

    def session(self, owner, name, sid):
        require(name in pricing.ARMS, "only source pairs can run")
        return super().session(owner, name, sid)


def _register(meter, payload):
    """Standalone, fresh allocation. There is no screening or transfer decision to debit."""
    meter._refresh()
    meter.guard()
    grant = meter.grant
    plan = payload["plan"]
    require(
        meter.head is None
        and not meter.report()["pending"]
        and not meter.state["sections"]
        and not meter.state["closed"]
        and _on_device(grant)
        and pricing.marked(plan)
        and all(
            a["hardware_sha256"] == grant["hardware_sha256"]
            and a["devices"] == len(grant["resources"])
            for a in plan["arms"].values()
        )
        and payload["limit_ns"] == grant["limit_ns"],
        "need unused control allocation for the same devices",
    )
    manifest = dict(
        schema=budget.task.SCHEMA,
        allocation_sha256=grant["allocation_sha256"],
        hardware_sha256=grant["hardware_sha256"],
        clock_sha256=meter.clock_sha256,
        plan_sha256=digest(plan),
        price_sha256=digest(payload["price"]),
        limit_ns=grant["limit_ns"],
        benchmark_limit_ns=payload["limit_ns"],
        decision_sha256=None,
        screen_ledger_sha256=None,
        diagnostic_sha256=None,
        ledger_sha256=None,
        failures_sha256=None,
        leases=[],
        screen_failures=[],
    )
    state = dict(task_manifest=manifest, task_sha256=digest(manifest), screen_ledger=None)
    bill = budget.account(**payload, **state)
    require(bill["eligible_for_review"], "source comparison is not funded")
    req = dict(
        action="open_control_register",
        review_sha256=grant["review_sha256"],
        budget_sha256=digest(bill),
        task_sha256=state["task_sha256"],
    )
    require(meter.approve(deepcopy(req)) == digest(req), "unapproved control registration")
    meter._refresh()
    require(meter.head is None, "changed allocation during review")
    meter.state["initial"] = deepcopy(state)
    meter._save()
    return state, bill


def _issue(review, plan, state, bill):
    return dict(
        review_sha256=review,
        task_sha256=state["task_sha256"],
        section=bill["next_section"],
        decision_sha256=None,
        plan_sha256=digest(plan),
        budget_sha256=digest(bill),
        purpose=pricing.PURPOSE,
    )


def _close(plan, state, bill, receipts, events):
    return dict(
        section=bill["next_section"],
        plan_sha256=digest(plan),
        receipt=receipts[-1],
        activations=events,
        receipts_sha256=list(map(digest, receipts)),
        previous={k: v for k, v in state.items() if k not in ("previous", "previous_account")},
        idempotency_key=digest([state["task_sha256"], digest(receipts[-1])]),
    )


def _collect(runtime, payload, output):
    plan = payload["plan"]
    meter = runtime.billing
    state, bill = _register(meter, payload)
    factory = switch_rank_runtime.make_factory(runtime.open_session, journal=runtime.audit)
    receipts, activations, seen = [], [], set()
    for i in range(2):
        require(
            bill["eligible_for_review"] and bill["next_section"] == list(budget.STEPS[i]),
            "failed source admission, outputs or budget",
        )
        req = _issue(meter.grant["review_sha256"], plan, state, bill)
        require(runtime.authorize(deepcopy(req)) == digest(req), "unapproved source section")
        events = []

        def audit(event):
            events.append(deepcopy(event))
            runtime.audit(event)

        receipt = cycle.dispatch.engine.collect_next(
            **payload,
            **state,
            receipts=receipts,
            factory=factory,
            audit=audit,
            timeout_s=runtime.timeout,
        )
        cycle._activations(plan, receipt, events, state["task_sha256"], seen)
        receipts.append(receipt)
        activations.append(events)
        host.cycle._record(output / f"section-{i}.json", dict(receipt=receipt, activations=events))
        closed = runtime.settle(_close(plan, state, bill, receipts, events))
        state, bill = cycle._advance(payload, receipts, state, bill, closed)
    accounting = dict(
        price=payload["price"],
        limit_ns=payload["limit_ns"],
        **{k: state[k] for k in ("task_manifest", "task_sha256", "ledger")},
    )
    doc = dict(
        schema=SCHEMA,
        receipts=receipts,
        activations=activations,
        accounting=accounting,
        settlement=meter.assert_released(),
        grant=meter.grant,
        owners=[item["owner"] for item in meter.state["closed"]],
    )
    if getattr(runtime, "coordinated_dp", False):
        doc["replicas"] = deepcopy(runtime.replica_evidence)
    return dict(plan=plan, evidence=doc)


def _prefix(accounting, receipts):
    """Rebuild the exact task shape archived by Settlement after each close."""
    manifest = accounting["task_manifest"]
    n = len(receipts)
    closed = {}
    if n:
        ledger = accounting["ledger"]
        closed["ledger"] = dict(
            ledger, leases=ledger["leases"][:n], receipts_sha256=digest(list(map(digest, receipts)))
        )
    manifest = dict(
        manifest,
        leases=manifest["leases"][:n],
        ledger_sha256=digest(closed["ledger"]) if n else None,
    )
    return dict(closed, task_manifest=manifest, task_sha256=digest(manifest))


def _history(plan, doc):
    """Recompute the initial register and both owner, request and release chains."""
    grant, owners, accounting = doc["grant"], doc["owners"], doc["accounting"]
    pin = digest(grant)
    _check(grant, pin)
    job = control._job(plan, accounting["price"])
    manifest = accounting["task_manifest"]
    require(
        _on_device(grant)
        and grant["review_sha256"] == digest(job)
        and grant["allocation_sha256"] == manifest["allocation_sha256"]
        and grant["hardware_sha256"] == job["hardware_sha256"] == manifest["hardware_sha256"]
        and grant["limit_ns"] == accounting["limit_ns"]
        and all(a["devices"] == len(grant["resources"]) for a in plan["arms"].values())
        and len(owners) == 2,
        "different control review or allocation",
    )
    _journal(plan, doc)


def _journal(plan, doc):
    grant, owners, accounting = doc["grant"], doc["owners"], doc["accounting"]
    pin = digest(grant)
    manifest = accounting["task_manifest"]
    payload = dict(plan=plan, price=accounting["price"], limit_ns=grant["limit_ns"])
    state = dict(_prefix(accounting, []), screen_ledger=None)
    bill = budget.account(**payload, **state)
    journal = dict(closed=[], sections=[], initial=state)

    def head(previous):
        return digest(
            dict(previous=previous, grant=pin, clock=manifest["clock_sha256"], state=journal)
        )

    last = head(None)
    seen = set()
    for i, owner in enumerate(owners):
        receipts = doc["receipts"][: i + 1]
        events = doc["activations"][i]
        cycle._activations(plan, receipts[-1], events, state["task_sha256"], seen)
        request = _issue(grant["review_sha256"], plan, state, bill)
        close = _close(plan, state, bill, receipts, events)
        proof = digest([close["idempotency_key"], list(map(digest, events))])
        lease = dict(accounting["ledger"]["leases"][i])
        lease.pop("activations")
        require(
            bill["eligible_for_review"]
            and bill["next_section"] == list(budget.STEPS[i])
            and owner["purpose"] == "benchmark"
            and owner["request_sha256"] == digest(request)
            and owner["grant_sha256"] == pin
            and owner["start_ns"] == lease["start_ns"]
            and lease["lease_sha256"] == digest(owner)
            and lease["release_sha256"] == digest([digest(owner), proof, lease["end_ns"]]),
            "different control authorization, activation events or release proof",
        )
        closed = _prefix(accounting, receipts)
        journal["sections"].append(
            dict(request_sha256=digest(close), receipt_sha256=digest(receipts[-1]), result=closed)
        )
        journal["closed"].append(
            dict(purpose="benchmark", owner=owner, proof_sha256=proof, lease=lease)
        )
        last = head(last)
        if i == 0:
            state, bill = cycle._advance(payload, receipts, state, bill, closed)
    require(last == doc["settlement"]["head_sha256"], "different control settlement head")


def replay(plan, doc):
    """A closed two-section control never authorizes switching or supplies quality evidence."""
    require(
        pricing.marked(plan)
        and doc["schema"] == SCHEMA
        and len(doc["receipts"]) == len(doc["activations"]) == 2,
        "need two standalone source comparison originals",
    )
    accounting = doc["accounting"]
    settlement = doc["settlement"]
    ledger = accounting["ledger"]
    manifest = accounting["task_manifest"]
    require(
        accounting.keys() == {"task_manifest", "task_sha256", "ledger", "price", "limit_ns"}
        and _on_device(settlement)
        and settlement["pending"] is False
        and not settlement["overrun_card_ns"]
        and bound_sha(settlement["head_sha256"])
        and settlement["settlements"] == len(ledger["leases"]) == len(manifest["leases"]) == 2
        and not manifest["screen_failures"]
        and settlement["clock_sha256"] == manifest["clock_sha256"]
        and settlement["allocation_sha256"] == manifest["allocation_sha256"]
        and accounting["limit_ns"] == manifest["limit_ns"],
        "need two fully released control leases",
    )
    report = pricing.cost.workload.report(plan, *doc["receipts"], accounting=accounting)
    cross = report["separation"]
    task = cross["task"]
    require(
        report["rows_per_width"] == pricing.cost.workload.ROWS
        and report["valid_outputs"]
        and report["rank_steps_checked"]
        and report["primary"]["control"] == control.NATIVE
        and not report["coverage"]["full_chain"]
        and not report["ready_for_old_best"]
        and not cross["unbound_benchmark_releases"]
        and not cross["shortfall_ns"]
        and set(cross["budget_reasons"])
        in ({"control_complete"}, {"control_complete", "front_failed"})
        and task is not None
        and not task["reasons"]
        and task["manifest_sha256"] == accounting["task_sha256"]
        and task["charged_ns"] == settlement["settled_card_ns"]
        and settlement["by_purpose_card_ns"] == {"benchmark": task["charged_ns"]},
        "need valid, complete and fully paid source results",
    )
    executions = budget.separation.Executions()
    executions.formal(doc["receipts"], ledger, None, groups=True)
    if plan["preflight"]["profiles"]["new"].get("coordinated_dp", False) or "replicas" in doc:
        host.replica_probe.verify_control(plan, doc)
    _history(plan, doc)
    return report["primary"]["batches"], dict(
        report_sha256=digest(report), evidence_sha256=digest(doc), charged_ns=task["charged_ns"]
    )


def run(
    source,
    target,
    folder,
    *,
    shared,
    grant,
    grant_sha256,
    approve,
    archive,
    archive_sha256,
    release,
    case,
    old,
    config,
    results,
    selection,
    selection_sha256,
    auxiliary_layouts=None,
    timeout_s=300,
    coordinated_dp=False,
):
    """Scheduler-owned Linux entry under its external deadline, never activated by prepare."""
    require(
        sys.platform == "linux"
        and grant["scope"] == "ascend"
        and callable(approve)
        and type(coordinated_dp) is bool
        and type(timeout_s) is int
        and 1 <= timeout_s <= 600,
        "need an authorized Linux control comparison",
    )
    roots = (Path(source).absolute(), Path(target).absolute())
    out = _storage(folder, roots)
    _storage(shared, roots)
    meter = _Meter(shared, grant=grant, grant_sha256=grant_sha256, approve=approve)
    meter.guard()
    image = host.launch.audit_image("/", release)
    host.delivery.verify(archive, expected_sha256=archive_sha256, scripts=Path(__file__).parent)
    args = dict(
        case=case,
        old=old,
        config=config,
        coordinated_dp=coordinated_dp,
        image=image,
        archive_sha256=archive_sha256,
        hardware_sha256=grant["hardware_sha256"],
        auxiliary_layouts=auxiliary_layouts,
    )
    snapshots = list(map(host._snapshot, roots))
    plan = control.prepare(*roots, **args)
    job = control.draft(
        plan,
        results=results,
        selection=selection,
        selection_sha256=selection_sha256,
        image=image,
        archive_sha256=archive_sha256,
    )
    require(
        digest(job) == grant["review_sha256"] and job["estimated_card_ns"] <= grant["limit_ns"],
        "unreviewed or unfunded source study",
    )
    control.calibration.check_allocations(
        results.values(), grant=meter.grant, clock_sha256=meter.clock_sha256
    )
    out.mkdir(mode=0o700, parents=False, exist_ok=False)
    _private(out)
    # Runtime roles are reversed only in this private, front-only plan.
    inputs = dict(
        source=roots[1],
        target=roots[0],
        review=job,
        review_sha256=digest(job),
        case=plan["preflight"]["profiles"]["new"],
    )
    runtime = host.Runtime(
        out / "runtime",
        inputs=inputs,
        meter=meter,
        image=image,
        package_sha256=archive_sha256,
        profiles={},
        references={},
        prompts=[],
        timeout_s=timeout_s,
        coordinated_dp=coordinated_dp,
    )
    require(
        snapshots == [runtime.snapshots[k] for k in ("target", "source")], "changed source pair"
    )
    runtime.bind_plan(plan, None)
    try:
        record = _collect(
            runtime, dict(plan=plan, price=job["price"], limit_ns=grant["limit_ns"]), out
        )
        replay(plan, record["evidence"])
        host.cycle._record(out / "comparison.json", record)
        return record
    except BaseException:
        meter.abort()
        raise
