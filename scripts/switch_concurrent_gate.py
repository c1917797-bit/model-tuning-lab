"""Join the final fixed task to an independently replayed service allocation."""

from copy import deepcopy

import switch_concurrent_link as link
from switch_trial import digest, require
from switch_tuning import bound_sha


def requested(plan):
    return "concurrent_validation" in plan.get("preflight", {}).get("profiles", {}).get("new", {})


def action(summary):
    if summary is None or summary["status"] == "pending":
        return "need_concurrent"
    if summary["status"] == "passed":
        return None
    # Incomplete streams, order sensitivity and unstable controls do not establish
    # that the treatment itself regressed. Retain the failure without a positive.
    for panel in summary["comparisons"]:
        reasons = panel["comparison"]["reasons"]
        if reasons and all(r.startswith(("regression.", "pooled_regression.")) for r in reasons):
            return "concurrent_veto"
    return "review_concurrent"


def bind(result, accounting, proof):
    """The fixed observation retains its costs. Quality gets a later time floor and a new identity."""
    plan, perf = result["plan"], result["performance"]
    obs = perf["observation"]
    manifest = accounting["task_manifest"]
    require(
        requested(plan)
        and perf["passed"] is True
        and plan["scope"] == "offline_engine"
        and type(obs) is dict
        and "concurrent_sha256" not in obs
        and digest(manifest) == accounting["task_sha256"] == obs["task_sha256"]
        and obs["clock_sha256"] == manifest["clock_sha256"]
        and obs["released_ns"] == max(row["end_ns"] for row in manifest["leases"]),
        "service requires a completed fixed task",
    )
    summary = link.verify(plan, manifest, proof)
    require(
        summary["task_sha256"] == obs["task_sha256"]
        and summary["end_ns"] > obs["released_ns"]
        and summary["status"] in ("pending", "failed", "passed"),
        "different concurrent task or time",
    )
    result["concurrent"] = summary
    if summary["status"] == "passed":
        require(
            set(obs["proofs"]).isdisjoint(summary["proofs"]),
            "reused service or fixed proof",
        )
        perf["observation"] = dict(
            obs,
            proofs=sorted([*obs["proofs"], *summary["proofs"]]),
            fixed_released_ns=obs["released_ns"],
            released_ns=summary["end_ns"],
            concurrent_sha256=digest(summary),
        )
    return summary


def check_quality(plan, obs):
    if requested(plan):
        require(
            bound_sha(obs.get("concurrent_sha256"))
            and type(obs.get("fixed_released_ns")) is int
            and 0 < obs["fixed_released_ns"] < obs["released_ns"],
            "need_concurrent",
        )


def stage(log, result, advance, *, write):
    """Seal only terminal heads. A retry of a partial prefix belongs to the service journal."""
    stored = log.take("concurrent") if log.next() == "concurrent" else None
    require(stored is not None or log.next() is None, "quality without a settled service")
    proof = None
    if advance is not None:
        snapshot = dict(result, completed_sections=4, progress_sha256=log.pin)
        proof = advance(deepcopy(snapshot), write=write and stored is None)
    if stored is not None:
        require(
            (advance is None and not write) or digest(proof) == digest(stored["proof"]),
            "different service head",
        )
        proof = stored["proof"]
    if proof is None:
        return False

    doc = result["evidence"]
    summary = bind(result, doc["accounting"], proof)
    record = dict(proof=proof, summary_sha256=digest(summary))
    if stored is not None:
        require(
            summary["status"] != "pending" and digest(stored) == digest(record),
            "different service replay",
        )
    elif summary["status"] == "pending" or not write:
        return False
    else:
        log.put("concurrent", record)
    doc["concurrent_proof"] = proof
    reason = action(summary)
    if reason:
        result.update(status=reason)
    return reason is None


def feedback(facts):
    """Replay the originals when using a historical result, including after a restart."""
    connection = facts.get("concurrent_link")
    if connection is None:
        require("concurrent" not in facts, "unbound concurrent verdict")
        return None
    obs = facts["performance"]["observation"]
    manifest = connection["manifest"]
    require(
        facts["performance"]["passed"] and digest(manifest) == obs["task_sha256"],
        "different historical service task",
    )
    summary = link.verify(facts["plan"], manifest, connection["proof"])
    require(
        digest(summary) == digest(facts["concurrent"]) and summary["status"] != "pending",
        "different or partial service history",
    )
    if summary["status"] == "passed":
        check_quality(facts["plan"], obs)
        require(
            obs["concurrent_sha256"] == digest(summary)
            and obs["clock_sha256"] == manifest["clock_sha256"]
            and set(summary["proofs"]).issubset(obs["proofs"])
            and obs["fixed_released_ns"] == max(row["end_ns"] for row in manifest["leases"])
            and obs["released_ns"] == summary["end_ns"],
            "stale service observation",
        )
    return summary
