"""Resume a public evaluation without shortening, mixing or silently rerunning suites."""

from copy import deepcopy
import json
import os
import time

import switch_ascend_public_quality as public
import switch_ascend_quality_queue as queue
import switch_cycle_engine as cycle
import switch_cycle_quality as quality
import switch_rewrite_concurrent as concurrent
from switch_trial import digest, require
from switch_tuning import bound_sha


def _room(host):
    settled = host.billing.assert_released()["settled_card_ns"]
    grant = host.billing.grant
    return dict(
        wall_ns=max(0, grant["expires_unix_ns"] - time.time_ns()),
        card_ns=max(0, grant["limit_ns"] - settled),
    )


def remaining(host, check):
    room = _room(host)
    if check["estimated_wall_ns"] >= room["wall_ns"]:
        return "authorization_window"
    if check["estimated_card_ns"] > room["card_ns"]:
        return "insufficient_card_time"
    return None


def _read(folder, seal, pin):
    path, started = folder / "result.json", folder / "started"
    require(
        not any(p.is_symlink() for p in (folder, seal, path, started)),
        "linked public assessment",
    )
    if not path.exists():
        require(
            not started.exists() and not seal.exists(),
            "interrupted public quality run, reconcile first",
        )
        return None
    outcome = json.loads(path.read_bytes())
    require(
        seal.is_file()
        and seal.read_text(encoding="ascii") == outcome["sha256"] == digest(outcome["record"])
        and outcome["record"]["quality"]["contract_sha256"] == pin
        and started.is_file()
        and started.read_text(encoding="ascii") == pin,
        "public assessment drift",
    )
    return outcome["record"]["quality"]


def _collect(host, job, initial, folder, seal, contract, request, check, write, parent=None):
    pin = digest(contract)
    request["contract_sha256"] = pin
    if write:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        cycle._record(folder / "contract.json", contract)

    def allow(op):
        require(write and op["contract_sha256"] == pin, "unbound public evaluation")
        req = dict(
            op,
            review_sha256=host.inputs["review_sha256"],
            task_sha256=initial["task_sha256"],
            progress_sha256=job["progress_sha256"],
            preflight_sha256=check["preflight_sha256"],
            quality_timeout_s=host.quality_timeout,
        )
        if "concurrent_sha256" in job["performance"]["observation"]:
            req["concurrent_sha256"] = digest(job["concurrent"])
        if parent is not None:
            require(op["datasets"] == [check["next_dataset"]], "different queued suite")
            req.update(
                parent_contract_sha256=parent,
                estimated_wall_ns=check["estimated_wall_ns"],
                estimated_card_ns=check["estimated_card_ns"],
            )
        require(remaining(host, check) is None, "expired public quality budget")
        require(host.authorize(deepcopy(req)) == digest(req), "public evaluation denied")
        require(remaining(host, check) is None, "expired public quality budget")
        with (folder / "started").open("x", encoding="ascii") as f:
            f.write(pin)
            f.flush()
            os.fsync(f.fileno())
        return digest(op)

    callback = quality.bind(host.open_quality, audit=host.audit, timeout_s=host.quality_timeout)
    outcome = public.collect(
        job["plan"],
        job["performance"]["observation"],
        request,
        activate=callback if write else None,
        authorize=allow,
        sandbox=host.sandbox,
    )
    if outcome["evidence"] is not None:
        host.billing.assert_released()
        with seal.open("x", encoding="ascii") as f:
            f.write(digest(outcome))
            f.flush()
            os.fsync(f.fileno())
        cycle._record(folder / "result.json", dict(record=outcome, sha256=digest(outcome)))
    return outcome["quality"]


def _one(host, job, request, ds):
    single = deepcopy(request)
    single["spec"]["datasets"] = {ds: single["spec"]["datasets"][ds]}
    single["paths"] = {ds: single["paths"][ds]}
    child = public.freeze(
        job["plan"], job["performance"]["observation"], single, sandbox=host.sandbox
    )
    require(child["datasets"] == [ds], "queued suite no longer available")
    return child, single


def _suite_files(host, folder, parent, ds):
    return folder / ds, host.billing.root / ("quality-" + digest([parent, ds]) + ".sha256")


def _has_history(host, folder, parent, ds):
    return any(p.exists() or p.is_symlink() for p in _suite_files(host, folder, parent, ds))


def _advance(host, job, initial, folder, contract, request, check, panel, write):
    pin = check["preflight_sha256"]
    require(bound_sha(pin), "invalid public preflight key")
    path = host.audit_root / (pin + ".json")
    require(path.is_file() and not path.is_symlink(), "invalid public preflight file")
    report = json.loads(path.read_bytes())
    require(
        digest(report) == pin
        and report["plan_sha256"] == contract["plan_sha256"]
        and all(report[k] == v for k, v in check.items() if k != "preflight_sha256"),
        "different public queue preflight",
    )
    if report["status"] == "unverifiable":
        # A global renderer failure has no trusted measurements for any suite.
        # Per-suite round-trip failures are isolated only with complete arm reports.
        if set(report["arms"]) != set(queue.ARMS):
            return panel
        local = {
            f"{name}.{ds}.{issue}"
            for name, arm in report["arms"].items()
            for ds, row in arm["datasets"].items()
            for issue in row["reasons"]
        }
        issues = set(report["reasons"]) - {"authorization_window"}
        if not issues or issues != local:
            return panel
    require(report["pending"] == contract["pending"], "changed public quality availability")
    parent = digest(contract)
    parts = panel["independent_suites"] = {}
    failed = {}
    done = set()

    def retain(ds, child_panel):
        require(
            not child_panel["public_quality_pass"] and set(child_panel["datasets"]) <= {ds},
            "invalid independent suite evidence",
        )
        parts[ds] = child_panel
        if child_panel["veto"]:
            panel.update(veto=True, public_status="regression", reason="independent_regression")
        if ds not in child_panel["datasets"]:
            failed[ds] = child_panel["pending"].get(ds, "incomplete_grading")
        else:
            done.add(ds)

    for ds in contract["datasets"]:
        if _has_history(host, folder, parent, ds):
            subdir, seal = _suite_files(host, folder, parent, ds)
            child, _ = _one(host, job, request, ds)
            recorded = _read(subdir, seal, digest(child))
            if recorded is not None:
                retain(ds, recorded)
    if panel["veto"]:
        return panel
    choice = queue.select(report, **_room(host), completed=done, blocked=failed)
    panel["queue"] = choice
    ds = choice["next_dataset"]
    if not write or ds is None:
        return panel
    require(ds in contract["datasets"], "unexpected queued suite")
    child, single = _one(host, job, request, ds)
    subdir, seal = _suite_files(host, folder, parent, ds)
    require(_read(subdir, seal, digest(child)) is None, "concurrent public assessment")
    measured = _collect(host, job, initial, subdir, seal, child, single, choice, True, parent)
    retain(ds, measured)
    panel["attempted_dataset"] = ds
    if not panel["veto"]:
        panel["queue"] = queue.select(report, **_room(host), completed=done, blocked=failed)
    else:
        panel.pop("queue")
    return panel


def dispatch(host, job, initial, base, *, write):
    plan, obs = job["plan"], job["performance"]["observation"]
    if "concurrent_commitment" in getattr(host.billing, "state", {}) or concurrent.commitment(plan):
        summary = job.get("concurrent")
        require(
            type(summary) is dict
            and summary.get("status") == "passed"
            and obs.get("task_sha256") == summary.get("task_sha256")
            and obs.get("concurrent_sha256") == digest(summary)
            and obs.get("released_ns") == summary.get("end_ns")
            and summary.get("proofs")
            and set(summary["proofs"]).issubset(obs.get("proofs", ()))
            and callable(getattr(host.billing, "require_concurrent", None)),
            "need_concurrent",
        )
        host.billing.require_concurrent(plan, summary)
    request = deepcopy(host.quality_request)
    require(
        request["spec"]["environment_sha256"] == digest(host.image),
        "different public evaluation environment",
    )
    contract = public.freeze(plan, obs, request, sandbox=host.sandbox)
    pin = digest(contract)
    require(request.get("contract_sha256", pin) == pin, "different public evaluation contract")
    folder = base / "public" / pin
    seal = host.billing.root / ("quality-" + pin + ".sha256")
    previous = _read(folder, seal, pin)
    if previous is not None:
        return previous
    check, reason = host._quality_admission(contract, request)
    # A caller-pinned contract is indivisible. A child always needs its own authorization.
    split = (
        "contract_sha256" not in request
        and len(contract.get("datasets", ())) > 1
        and "preflight_sha256" in check
    )
    if (
        split
        and not reason
        and any(_has_history(host, folder, pin, ds) for ds in contract["datasets"])
    ):
        reason = "continue_independent_suites"
    if not reason:
        return _collect(host, job, initial, folder, seal, contract, request, check, write)
    panel = dict(
        status="business_pending",
        business_pending=True,
        passed=False,
        veto=False,
        scope=plan["scope"],
        public_status="pending",
        public_quality_pass=False,
        pending=deepcopy(contract["pending"]),
        datasets={},
        comparisons={},
        quality_evidence=False,
        service_evidence=False,
        deployment_permitted=False,
        contract_sha256=pin,
        reason=reason,
        preflight=deepcopy(check),
    )
    if split:
        return _advance(host, job, initial, folder, contract, request, check, panel, write)
    return panel
