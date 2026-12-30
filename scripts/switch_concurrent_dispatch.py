"""Join a scheduler-owned serving supervisor to the verified four-section task."""

from copy import deepcopy
from multiprocessing.reduction import ForkingPickler
import time

import switch_ascend_lease as leases
import switch_concurrent_host as service
import switch_concurrent_link as link
import switch_large_metrics as metrics
import switch_rewrite_concurrent as online
from switch_trial import digest, require
from switch_tuning import bound_sha


def options(config):
    """Keep live supervisor callbacks private. Only the proof is serializable."""
    if config is None or callable(config):
        return config
    require(
        type(config) is dict
        and config.keys()
        == {"grant", "grant_sha256", "head_sha256", "factory", "approve", "sessions"}
        and type(config["grant"]) is dict
        and (config["head_sha256"] is None or bound_sha(config["head_sha256"]))
        and type(config["sessions"]) is int
        and config["sessions"] >= 0,
        "invalid concurrent dispatch options",
    )
    leases._check(config["grant"], config["grant_sha256"])
    return dict(config, grant=deepcopy(config["grant"]))


def _fixed(host, result):
    plan, parent = result["plan"], host.billing
    hold = parent.state.get("concurrent_commitment")
    require(
        host.plan_pin == digest(host.plan) == digest(plan)
        and result.get("completed_sections") == 4
        and bound_sha(result.get("progress_sha256"))
        and result["performance"].get("passed") is True
        and len(parent.state["sections"]) == 4
        and hold
        and digest({key: result.get(key) for key in hold}) == digest(hold),
        "need the completed fixed task and matching service review",
    )
    manifest = parent.state["sections"][-1]["result"]["task_manifest"]
    doc = result["evidence"]
    accounting = doc["accounting"]
    require(
        digest(accounting["task_manifest"]) == accounting["task_sha256"] == digest(manifest)
        and len(doc["receipts"]) == 4
        and digest(result["performance"])
        == digest(metrics.assess(plan, doc["receipts"], accounting)),
        "different fixed evidence or task",
    )
    return manifest


def _request(parent, result, manifest):
    """Propose an allocation and recover the last parent-confirmed head, never authority."""
    plan = result["plan"]
    grant = dict(
        parent.grant,
        allocation_sha256=link.allocation(plan, manifest),
        review_sha256=result["concurrent_review_sha256"],
        limit_ns=result["concurrent_reserve_ns"],
    )
    prior = parent.state.get("concurrent", {})
    jobs = list(online.schedule(plan["repeats"]))
    done = prior.get("sessions", 0)
    spent = prior.get("settled_card_ns", 0)
    require(
        manifest["allocation_sha256"] == parent.grant["allocation_sha256"]
        and manifest["clock_sha256"] == parent.clock_sha256
        and manifest["plan_sha256"] == digest(plan)
        and prior.get("task_sha256", digest(manifest)) == digest(manifest)
        and 0 <= done <= len(jobs)
        and 0 <= spent <= grant["limit_ns"],
        "invalid parent allocation or progress",
    )
    remaining = 0 if prior.get("failure") else len(jobs) - done
    return dict(
        schema="switch-concurrent-dispatch/v1",
        grant=deepcopy(grant),
        parent_grant_sha256=parent.pin,
        parent_allocation_sha256=parent.grant["allocation_sha256"],
        parent_head_sha256=parent.head,
        clock_sha256=parent.clock_sha256,
        plan_sha256=digest(plan),
        task_sha256=digest(manifest),
        progress_sha256=result["progress_sha256"],
        previous_grant_sha256=prior.get("grant_sha256"),
        head_sha256=prior.get("head_sha256"),
        completed_sessions=done,
        required_sessions=len(jobs),
        remaining_sessions=remaining,
        next_job=jobs[done] if remaining else None,
        settled_card_ns=spent,
        remaining_card_ns=grant["limit_ns"] - spent,
    )


def _unused(parent, grant):
    """A missing independent head cannot authorize adopting any prior work."""
    key = grant["allocation_sha256"]
    marker = parent.root / (key + ".busy")
    require(
        "concurrent" not in parent.state and not marker.exists() and not marker.is_symlink(),
        "missing previous service head or outstanding owner",
    )
    for folder in (parent.root / key, service._records(parent.root, grant)):
        if folder.exists() or folder.is_symlink():
            leases._private(folder)
            require(not any(folder.iterdir()), "need the previous service head")


def _builtin(host, plan, review, meter):
    """Prepare inert handles. Only the lease owner may supply the sample and deadline."""
    from switch_concurrent_process import Session

    specs = host.concurrent_specs(plan, review, meter.grant)
    patch = host.patch
    if patch is not None:
        require(callable(patch), "need a serving patch factory")
        try:
            ForkingPickler.dumps(patch)
        except Exception:
            raise ValueError("serving patch cannot be spawned") from None

    def create(name, sample, hard):
        meter.guard()
        owner = meter.active
        require(
            name in specs
            and owner
            and owner["purpose"] == online.PURPOSE
            and owner["grant_sha256"] == meter.pin
            and sample == online.sample_id(digest(specs[name]["arm"]), "benchmark", digest(owner))
            and hard == owner["start_ns"] + review["session_s"] * online.S,
            "unbound serving lease, sample or deadline",
        )
        return Session(
            dict(specs[name], sample_sha256=sample),
            patch=patch if name == online.CANDIDATE else None,
            hard_deadline_ns=hard,
        )

    return create


def advance(host, result, *, write):
    require(type(write) is bool, "invalid concurrent dispatch mode")
    parent = host.billing
    parent.assert_released()
    config = options(getattr(host, "concurrent", None))
    if config is None:
        require("concurrent" not in parent.state, "need explicit service head on restart")
        return None
    root = parent.root.resolve(strict=True)
    require(root == parent.root, "linked service root")
    manifest = _fixed(host, result)
    if callable(config):
        parent_head = parent.head
        config = options(config(_request(parent, result, manifest), write=write))
        require(
            not callable(config) and parent.assert_released()["head_sha256"] == parent_head,
            "unexpected provider result or parent changed during service approval",
        )
        if config is None:
            require("concurrent" not in parent.state, "need explicit service head on restart")
            return None
    plan = result["plan"]
    grant, pin = config["grant"], config["grant_sha256"]
    head, sessions = config["head_sha256"], config["sessions"]
    checked, review = parent.check_concurrent(plan, grant, pin)
    require(
        digest(checked) == digest(manifest)
        and review["patch_sha256"] == host.patch_pin
        and (
            grant["scope"] != "ascend"
            or review["source"]["version"] == host.image["versions"]["vllm_ascend"]
        )
        and sessions <= review["sessions"],
        "different fixed task, serving image, patch or session count",
    )
    proof = dict(root=str(root), grant=grant, grant_sha256=pin, head_sha256=head)

    def reconcile():
        summary = parent.reconcile_concurrent(plan, proof, write=write)
        host.concurrent_head_sha256 = proof["head_sha256"]
        if write:
            host.concurrent = dict(config, head_sha256=proof["head_sha256"])
        return summary

    floor = manifest["leases"][-1]["end_ns"]
    if head is None:
        _unused(parent, grant)
    else:
        prior = reconcile()
        if prior["failure"] or prior["sessions"] == prior["required_sessions"]:
            return proof
        floor = prior["end_ns"]
    if not write or sessions == 0:
        return proof if head is not None else None
    factory = config["factory"]
    require(
        review.get("supervisor") in (None, "builtin" if factory is None else "external"),
        "different serving supervisor from reserved protocol",
    )
    require(
        (callable(factory) or factory is None and grant["scope"] == "ascend")
        and callable(config["approve"]),
        "need serving supervisor",
    )
    parent.guard()
    parent_head = parent.assert_released()["head_sha256"]
    next_entry = parent.folder / f"{parent.index:08d}.json"
    meter = leases.Meter(parent.root, grant=grant, grant_sha256=pin)
    require(
        meter.assert_released()["head_sha256"] == head
        and meter.clock_sha256 == parent.clock_sha256 == manifest["clock_sha256"]
        and time.perf_counter_ns() >= floor,
        "different prior service head, clock or release boundary",
    )
    if factory is None:
        factory = _builtin(host, plan, review, meter)

    def approved(grant_pin, job):
        require(grant_pin == pin, "different service grant")
        allowed = config["approve"](grant_pin, job)
        parent.guard()
        # Activation and cohort boundaries only. Avoid replaying an entire parent
        # journal in the serving lease. The final reconciliation rechecks it.
        require(
            parent.head == parent_head
            and not next_entry.exists()
            and not parent.report()["pending"],
            "parent changed during service",
        )
        return allowed

    report = service.run(plan, review, meter, factory=factory, approve=approved, sessions=sessions)
    proof["head_sha256"] = report["head_sha256"]
    require(
        bound_sha(proof["head_sha256"])
        and meter.assert_released()["head_sha256"] == proof["head_sha256"]
        and parent.assert_released()["head_sha256"] == parent_head,
        "unsettled serving head",
    )
    reconcile()
    return proof
