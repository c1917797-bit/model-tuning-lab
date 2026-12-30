"""Predeclare and collect a separate, priced, instrumented query_rewrite comparison."""

from copy import deepcopy
from pathlib import Path
import math
import time

import switch_profile as profile
import switch_query_rewrite as workload
import switch_rewrite_capture as capture
import switch_rewrite_cost as cost
import switch_rewrite_execution as execution
import switch_rewrite_metrics as metrics
import switch_rewrite_probe_usage as usage
import switch_rewrite_profile_series as series
import switch_rewrite_sites as sites
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha

ARMS = (metrics.CONTROL, metrics.CANDIDATE)
REQUEST = "switch-rewrite-probe/v1"
BUNDLE = "switch-rewrite-msprof/v1"
MANIFEST = "rewrite-msprof.json"


def _selection(plan, cell, part, mode):
    """Select whole frozen groups before observing either arm. Both use the same positions."""
    groups = cell["groups"]
    if mode == "all":
        return list(range(len(groups)))
    requests = plan["preflight"]["tokens"]["new"]["requests"]

    def load(index):
        return sum(requests[k]["input_tokens"] for k in groups[index]), index

    ids = sorted(range(len(groups)), key=load)
    if part == "coverage":
        # Padding is separately diagnosed. Always include the longest single prompt
        # and the most expensive group even when they are not in the same batch.
        longest = max(ids, key=lambda i: max(requests[k]["input_tokens"] for k in groups[i]))
        return sorted({ids[-1], longest})
    return sorted({ids[0], ids[(len(ids) - 1) // 2], ids[-1]})


def request(
    plan,
    price,
    *,
    limit_ns,
    overhead_ns,
    mode="stratified",
    host_events=False,
    allocations=False,
    site=None,
    budget_sha256=None,
    folder_sha256=None,
):
    """The same diagnostic allocation covers the whole series, including failures."""
    workload.check(plan)
    require(
        (budget_sha256 is None and folder_sha256 is None)
        or (bound_sha(budget_sha256) and bound_sha(folder_sha256)),
        "invalid profile budget or directory identity",
    )
    if site is not None:
        sites.check(site)
    require(
        type(allocations) is bool and (host_events or (not allocations and site is None)),
        "runtime calls and allocation evidence need host events",
    )
    require(
        plan["scope"] in ("offline_engine", "fixture") and execution.required(plan),
        "rank steps required for paired profiling",
    )
    require(
        mode in ("stratified", "all")
        and type(host_events) is bool
        and type(limit_ns) is int
        and limit_ns > 0
        and type(overhead_ns) is int
        and overhead_ns > 0,
        "invalid profile pricing",
    )
    metrics.check_stage(plan, metrics.CONTROL)
    bindings = cost._bindings(plan, price, digest(plan))
    rounds = plan["warmups"] + plan["repeats"]
    schedule = []
    total = 0
    for i, width in enumerate(metrics.WIDTHS):
        groups = []
        indices = {}
        for section in ("batches", "coverage"):
            cell = plan[section][i]
            indices[section] = _selection(plan, cell, section, mode)
            groups.extend(cell["groups"][j] for j in indices[section])
        arm_costs = {}
        for name in ARMS:
            rate = cost._activation(
                bindings[name], dict(batch=width, groups=groups), i, plan["max_tokens"]
            )
            arm_costs[name] = rate["total_ns"] + overhead_ns
        total += rounds * sum(arm_costs.values())
        schedule.append(dict(batch=width, indices=indices, groups=groups, card_ns=arm_costs))
    scripts = {
        name: script_id("switch_" + name + ".py")
        for name in (
            "profile",
            "attribution",
            "chain_bounds",
            "rewrite_chain",
            "rewrite_host",
            "rewrite_host_capture",
            "rewrite_allocation",
            "rewrite_sites",
            "rewrite_site_capture",
            "graph",
            "traffic",
            "rewrite_probe",
            "rewrite_probe_usage",
            "rewrite_profile_series",
            "rewrite_separation",
            "rewrite_task",
            "query_rewrite",
            "rewrite_dataset",
            "task_timeline",
            "screen_prefix",
            "screen_reprofile",
            "reprofile_recovery",
            "reprofile_incident",
            "reprofile",
            "screen_risk",
            "screen_leases",
            "rewrite_usage",
            "rewrite_cost",
            "rewrite_budget",
            "rewrite_variance",
            "rewrite_clock",
            "rewrite_export",
            "rewrite_exposure",
            "rewrite_msprof",
            "rewrite_diagnosis",
            "joint_rank",
            "joint_evidence",
        )
    }
    scripts["task_cost"] = script_id("task_cost.py")
    return dict(
        schema=REQUEST,
        budget_sha256=budget_sha256,
        folder_sha256=folder_sha256,
        plan=plan,
        price=price,
        limit_ns=limit_ns,
        overhead_ns=overhead_ns,
        mode=mode,
        host_events=host_events,
        allocations=allocations,
        site=site,
        schedule=schedule,
        rounds=rounds,
        quoted_ns=total,
        scripts=scripts,
        parser_sha256=profile._sha(profile._PATH),
        fits=total <= limit_ns,
        device_requested=False,
        deployment_permitted=False,
    )


def check(req):
    rebuilt = request(
        req["plan"],
        req["price"],
        limit_ns=req["limit_ns"],
        overhead_ns=req["overhead_ns"],
        mode=req["mode"],
        host_events=req["host_events"],
        allocations=req["allocations"],
        site=req["site"],
        budget_sha256=req["budget_sha256"],
        folder_sha256=req["folder_sha256"],
    )
    require(digest(req) == digest(rebuilt), "profile selection, code or price drift")
    require(req["fits"], "profile budget too small")
    return digest(req)


def sequence(req):
    for cell in req["schedule"]:
        for repeat in range(req["rounds"]):
            for name in ARMS if repeat % 2 == 0 else ARMS[::-1]:
                yield cell, repeat, name


def collect(
    req,
    root,
    activate,
    export,
    *,
    timeout_s=120,
    model_path=None,
    clock_sha256=None,
    history_sha256=None,
):
    """Already authorized owner supplies profiled engine and post-release exporter.

    export(sample_sha256, activation_sha256) returns a local export manifest.
    The owner must enforce deadlines, real lease caps and resource release.
    This collector never launches a profiler, service or plugin.
    """
    from switch_rewrite_msprof import Replay

    req = deepcopy(req)
    audit = Replay(req, Path(root), model_path=model_path)
    plan = req["plan"]
    require(
        plan["scope"] == "offline_engine" and plan["preflight"]["engine_inputs_checked"],
        "need fully checked profile inputs",
    )
    require(
        callable(activate)
        and callable(export)
        and type(timeout_s) in (float, int)
        and math.isfinite(timeout_s)
        and 1e-9 <= timeout_s <= 86400,
        "invalid profiler callbacks or deadline",
    )
    raw = workload.corpus()
    return _begin(audit, activate, export, raw, timeout_s, clock_sha256, history_sha256)


def _begin(audit, activate, export, raw, timeout_s, clock_sha256, history_sha256):
    """Rebuild the prefix before acquiring the exclusive log for this numbered pass."""
    require(not (audit.root / MANIFEST).exists(), "existing profile evidence")
    series.check_directory(audit.req, audit.root)
    history = series.before(audit.req, audit.root, clock_sha256)
    history.admit(audit.req, history_sha256, time.perf_counter_ns())
    audit.bind_history(history)
    with usage.journal(audit.root, audit.pin, clock_sha256, history=history) as log:
        return _run(audit, activate, export, raw, timeout_s, log=log)


def _run(audit, activate, export, raw, timeout_s, *, log=None):
    req = audit.req
    plan = req["plan"]
    records = []
    seen = set()
    require(log is not None or plan["scope"] == "fixture", "profile journal required")
    require(
        (req["budget_sha256"] is not None) == (audit.history is not None)
        and (audit.history is not None or plan["scope"] == "fixture"),
        "profile history required",
    )
    require(not audit.charges and not audit.closed, "start with a fresh profile audit")
    for index, (cell, repeat, name) in enumerate(sequence(req)):
        if not audit.affordable():
            if log:
                log.write("stop", reason="budget")
            raise ValueError("insufficient remaining profiling budget")
        start = time.perf_counter_ns()
        reason = "capture"
        try:
            arm = capture._arm(
                plan,
                name,
                cell["groups"],
                raw,
                log.track(activate, plan, index, start) if log else activate,
                seen,
                int(timeout_s * 1e9),
                purpose="msprof",
            )
            released = time.perf_counter_ns()
            if log:
                log.write("release", released_ns=released)
            reason = "export"
            bound = deepcopy(export(arm["sample_sha256"], arm["activation_sha256"]))
            row = dict(arm=arm, export=bound, started_ns=start, released_ns=released)
            reason = "audit"
            audit.add(cell, repeat, name, row)
            if log:
                log.write("accept", record_sha256=digest(row))
            records.append(row)
        except BaseException as error:
            if log:
                log.stop(reason, time.perf_counter_ns())
            if not isinstance(error, Exception):
                raise
            raise ValueError(
                "profile capture or export failed; review profile-usage before proceeding"
            ) from None
    bundle = dict(schema=BUNDLE, request=req, records=records)
    if log:
        log.write("done")
        bundle["journal"] = log.events
        usage.verify(req, log.events, records=records, history=audit.history)
    paid = sum(audit.charges)
    return bundle, dict(
        charged_floor_ns=paid,
        previous_charged_ns=audit.previous,
        total_charged_ns=paid + audit.previous,
        overrun_ns=max(0, paid + audit.previous - req["limit_ns"]),
        lease_verified=False,
        performance_evidence=False,
    )
