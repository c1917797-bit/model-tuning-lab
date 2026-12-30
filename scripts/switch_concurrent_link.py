"""Reconcile one independently leased online matrix with an already verified fixed task."""

from pathlib import Path

import switch_ascend_lease as leases
import switch_concurrent_host as host
import switch_rewrite_concurrent as online
from switch_rewrite_separation import fingerprint
from switch_trial import digest, require
from switch_tuning import bound_sha


def _allocation(manifest, review):
    return digest(
        ["switch-concurrent-allocation/v1", manifest["allocation_sha256"], digest(manifest), review]
    )


def allocation(plan, manifest):
    """Derive a distinct grant identity from the final fixed manifest, including its leases."""
    commitment = online.commitment(plan)
    require(
        commitment and bound_sha(manifest.get("allocation_sha256")),
        "missing concurrent reservation",
    )
    return _allocation(manifest, commitment["concurrent_review_sha256"])


def _claim(slot, after, seen):
    start, end, devices = (slot.get(k) for k in ("start_ns", "end_ns", "devices"))
    require(
        type(start) is int
        and type(end) is int
        and after <= start < end
        and type(devices) is int
        and devices > 0,
        "invalid or overlapping service and fixed leases",
    )
    for k in ("lease_sha256", "release_sha256"):
        pin = slot.get(k)
        require(bound_sha(pin) and pin not in seen, "missing or reused lease or release")
        seen.add(pin)
    return (end - start) * devices


def _fixed(plan, manifest, reserve):
    spec = plan["arms"][online.CONTROL]
    require(
        type(manifest) is dict
        and manifest.get("schema") == "switch-rewrite-task/v1"
        and manifest.get("plan_sha256") == digest(plan)
        and manifest.get("hardware_sha256") == spec["hardware_sha256"]
        and all(
            bound_sha(manifest.get(k))
            for k in ("clock_sha256", "allocation_sha256", "ledger_sha256")
        )
        and all(type(manifest.get(k)) is int for k in ("limit_ns", "benchmark_limit_ns"))
        and type(manifest.get("leases")) is list
        and len(manifest["leases"]) >= 4
        and "control_study" not in plan["preflight"]["profiles"]["new"],
        "need the settled fixed task and matching plan",
    )
    seen = set()
    cursor = total = formal = 0
    for i, slot in enumerate(manifest["leases"]):
        require(
            type(slot) is dict
            and slot.get("purpose")
            in ("benchmark", "failure", "screen", "screen_failure", "diagnostic")
            and (slot["purpose"] == "benchmark") == (i >= len(manifest["leases"]) - 4),
            "expected four final benchmark leases",
        )
        cost = _claim(slot, cursor, seen)
        cursor = slot["end_ns"]
        total += cost
        if slot["purpose"] in ("benchmark", "failure"):
            require(slot["devices"] == spec["devices"], "different benchmark device count")
            formal += cost
    require(
        total + reserve <= manifest["limit_ns"]
        and formal + reserve <= manifest["benchmark_limit_ns"],
        "fixed task left insufficient concurrent reserve",
    )


def check_grant(plan, manifest, grant, grant_sha256):
    """Check the dedicated whole-matrix grant. The dispatcher still owns live admission."""
    require(type(grant) is dict and bound_sha(grant_sha256), "missing service grant")
    leases._check(grant, grant_sha256)
    reserve = online.commitment(plan)
    require(reserve, "missing concurrent reservation")
    _fixed(plan, manifest, reserve["concurrent_reserve_ns"])
    pin = reserve["concurrent_review_sha256"]
    approval = online.review(plan, **online._settings(plan))
    require(
        grant["allocation_sha256"] == _allocation(manifest, pin) != manifest["allocation_sha256"]
        and grant["hardware_sha256"] == manifest["hardware_sha256"]
        and grant["scope"] == approval["scope"]
        and grant["review_sha256"] == pin == digest(approval)
        and grant["limit_ns"] == reserve["concurrent_reserve_ns"]
        and all(arm["devices"] == len(grant["resources"]) for arm in plan["arms"].values()),
        "different concurrent allocation, scope, hardware, review or reserve",
    )
    return approval


def _summary(manifest, proof, report, journal):
    grant = proof["grant"]
    seen = {slot[k] for slot in manifest["leases"] for k in ("lease_sha256", "release_sha256")}
    cursor = manifest["leases"][-1]["end_ns"]
    spent = 0
    count = report["sessions"]
    require(0 < count <= len(journal), "missing concurrent sessions")
    for slot in journal[:count]:
        require(
            slot["clock_sha256"] == manifest["clock_sha256"]
            and slot["hardware_sha256"] == manifest["hardware_sha256"]
            and slot["devices"] == len(grant["resources"]),
            "different service clock, hardware or devices",
        )
        spent += _claim(slot, cursor, seen)
        cursor = slot["end_ns"]
    require(0 < spent == report["settled_card_ns"] <= grant["limit_ns"], "wrong service charge")
    status = "failed" if report["failure"] else "pending"
    if report["online_passed"]:
        require(
            status != "failed"
            and report["scope"] == grant["scope"] == "ascend"
            and report["timing_measured"]
            and count == report["required_sessions"],
            "incomplete or non-production online matrix",
        )
        status = "passed"
    return dict(
        status=status,
        task_sha256=digest(manifest),
        grant_sha256=proof["grant_sha256"],
        end_ns=cursor,
        report_sha256=digest(report),
        proofs=sorted(
            fingerprint(slot[k])
            for slot in journal[:count]
            for k in ("lease_sha256", "release_sha256")
        ),
        **{
            k: report[k]
            for k in (
                "review_sha256",
                "head_sha256",
                "settled_card_ns",
                "sessions",
                "required_sessions",
                "failure",
                "diagnostic",
                "comparisons",
            )
        },
    )


def verify(plan, manifest, proof, *, previous=None):
    """Read the actual private prefix. No caller-supplied scores or cached verdicts."""
    require(
        type(proof) is dict
        and proof.keys() == {"root", "grant", "grant_sha256", "head_sha256"}
        and type(proof["root"]) is str
        and Path(proof["root"]).is_absolute()
        and bound_sha(proof["head_sha256"])
        and (previous is None or type(previous) is dict and bound_sha(previous.get("head_sha256"))),
        "expected private concurrent settlement proof",
    )
    approval = check_grant(plan, manifest, proof["grant"], proof["grant_sha256"])
    root = Path(proof["root"])
    require(root.resolve(strict=True) == root, "linked or noncanonical service root")
    audit = {}
    report = host.replay(
        plan,
        approval,
        **proof,
        _audit=audit,
        _prior_head=previous["head_sha256"] if previous is not None else None,
    )
    journal = audit["leases"]
    require(report["sessions"] == len(journal), "skipped concurrent sessions")
    if previous is not None:
        require(
            "prior" in audit
            and digest(previous) == digest(_summary(manifest, proof, audit["prior"], journal))
            and (previous["sessions"] == len(journal) or previous["status"] == "pending"),
            "changed or terminated concurrent prefix",
        )
    return _summary(manifest, proof, report, journal)
