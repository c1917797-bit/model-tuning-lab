"""Reconcile released post-screen failures against the original settlement and collector."""

from copy import deepcopy
from pathlib import Path

from switch_query_rewrite import _load
import switch_reprofile_recovery as recovery
import switch_rewrite_usage as usage
from switch_trial import digest, require
from switch_tuning import bound_sha


def verify_failure(event, closed, incident, authorization, *, grant=None):
    """Recheck a journaled profile exit without launching or issuing another charge."""
    try:
        _verify(event, closed, incident, authorization, grant)
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("malformed failed reprofile settlement") from exc


def _verify(event, closed, incident, authorization, grant):
    usage._fields(closed, recovery.SLOT + " prior_sha256 incident_sha256")
    recovery.incident.verify(incident, authorization["request_sha256"])
    count = closed["devices"]
    run = incident["run_id"]
    ranks, exits = event["activations"], event["releases"]
    require(
        incident["released"] is True
        and authorization["action"] in ("screen_and_reprofile", "reprofile_only")
        and event["run_id"] == authorization["run_id"] == run
        and authorization.get("phase", incident["reprofile_phase"]) == incident["reprofile_phase"]
        and closed["incident_sha256"] == incident["incident_sha256"]
        and all(bound_sha(v) for k, v in closed.items() if k.endswith("_sha256"))
        and usage._number(closed["start_ns"])
        and usage._number(closed["end_ns"])
        and closed["start_ns"] < closed["end_ns"]
        and closed["release_sha256"]
        == digest([closed["lease_sha256"], digest(event), closed["end_ns"]])
        and type(count) is int
        and count == incident["devices"] == len(ranks) == len(exits) - 1
        and all(e["run_id"] == run and e["released"] is True for e in exits),
        "unbound reprofile incident or release",
    )
    if grant is not None:
        require(
            grant["review_sha256"] == authorization["review_sha256"]
            and count == len(grant["resources"])
            and closed["hardware_sha256"] == grant["hardware_sha256"],
            "different reprofile grant",
        )
    # Rank clocks are realtime. Only the lease and its independent review use
    # the monotonic settlement clock.
    clock = ranks[0]["clock_sha256"]
    seen = {clock, incident["runtime_sha256"], incident["treatment_sha256"]}
    require(bound_sha(clock), "missing common profiling clock")
    for i, rank in enumerate(ranks):
        require(
            type(rank["rank"]) is int
            and rank["rank"] == i
            and rank["run_id"] == run
            and rank["clock_sha256"] == clock
            and rank["identity_sha256"] == incident["runtime_sha256"]
            and rank["treatment_sha256"] == incident["treatment_sha256"]
            and rank["profiling"] is False
            and rank["activation_sha256"] == exits[i]["activation_sha256"],
            "different reprofile worker",
        )
        usage._claim(seen, rank["activation_sha256"])
    for exit_record in exits:
        usage._claim(seen, exit_record["release_sha256"])

    record = incident["collector"] or {}
    overlap = record.get("overlap_failure")
    layout = event.get("layout")
    if record.get("status") == "collected":
        require(
            digest(record.get("layout")) == digest(layout)
            and (layout is None or digest(record["exports"]) == digest(event["exports"])),
            "different completed capture or worker exports",
        )
    require(
        ("overlap_failure_sha256" in event) == (overlap is not None)
        and (overlap is None or event["overlap_failure_sha256"] == digest(overlap))
        and ("layout" not in event or type(layout) is dict)
        and (overlap is None or digest(layout) == digest(overlap["layout"]))
        and ("layout" not in record or digest(layout) == digest(record["layout"])),
        "different overlap failure or collector layout",
    )
    if layout is not None:
        plan = dict(treatment_sha256=incident["treatment_sha256"], expected_ranks=count)
        recovery.incident.collector_api._layout(plan, layout)
        require(
            layout["lease_sha256"] == closed["lease_sha256"]
            and layout["clock_sha256"] == clock
            and all(
                all(a[k] == b[k] for k in ("rank", "device", "activation_sha256"))
                and ("worker_sha256" not in b or a["worker_sha256"] == b["worker_sha256"])
                for a, b in zip(ranks, layout["ranks"])
            )
            and (
                grant is None
                or (
                    layout["grant_sha256"] == digest(grant)
                    and layout["resources"] == grant["resources"]
                )
            ),
            "different failed profile allocation",
        )


def reconcile(meter, folder, request, prior, authorization):
    """Bind the most recently released child to immutable trial files. Never adopt an orphan."""
    meter._refresh()
    require(
        meter.child
        and meter.profile_event
        and meter.active is None
        and meter.pending is None
        and not meter.report()["pending"]
        and meter.head == meter.admission_head
        and meter.action in ("screen_and_reprofile", "reprofile_only")
        and digest(authorization) == digest(meter.request)
        and digest(request) == authorization["request_sha256"]
        and digest(prior) == digest(meter.state["source"])
        and meter.state["closed"],
        "missing current released reprofile or different screen prefix",
    )
    return rebuild(
        meter,
        folder,
        prior,
        authorization,
        deepcopy(meter.profile_event),
        meter.last_screen,
        live=True,
    )


def rebuild(meter, folder, prior, authorization, event, last_screen, *, live):
    """Rebuild only a closed child, from a current owner or an independently checked archive."""
    record = meter.state["closed"][-1]
    owner, lease = record["owner"], record["lease"]
    require(
        record["purpose"] == owner["purpose"] == "reprofile"
        and type(owner["pid"]) is int
        and owner["pid"] > 0
        and (not live or owner["pid"] == meter.pid)
        and owner["grant_sha256"] == meter.pin
        and owner["request_sha256"] == digest(authorization)
        and record["proof_sha256"] == digest(event)
        and lease["lease_sha256"] == digest(owner)
        and lease["clock_sha256"] == meter.clock_sha256
        and lease["start_ns"] == owner["start_ns"]
        and (not live or digest(lease) == digest(meter.child)),
        "changed reprofile lease, approval or exit",
    )
    folder = Path(folder)
    incident = _load(folder / "reprofile-incident.json")
    closed = dict(lease, prior_sha256=digest(prior), incident_sha256=incident["incident_sha256"])
    verify_failure(event, closed, incident, authorization, grant=meter.grant)
    source, receipt, _ = recovery.recover(folder, prior, digest(prior), closed, digest(closed))
    failures = source["leases"][-1][recovery.FAILURES]
    original = recovery.raw(receipt)
    if len(failures) > 1:
        original[recovery.PIN] = digest(failures[:-1])
    require(
        digest(original) == last_screen and digest(failures[-1]["incident"]) == digest(incident),
        "different released screening receipt",
    )
    return source, closed, event


def reviewed(source, req, now, screen=None):
    """Compute the proposed reviewed prefix before asking the independent approver."""
    usage._fields(
        req,
        "action header_sha256 review_sha256 request_sha256 profile_sha256 run_id "
        "timeout_s previous_sha256 phase attempt_sha256 failure_review source_sha256 receipt_sha256",
    )
    result = deepcopy(source)
    require(result["leases"], "missing failed reprofile")
    parent = result["leases"][-1]
    require(recovery.waiting(parent) and "reprofile" not in parent, "no pending reprofile review")
    attempts = parent[recovery.FAILURES]
    failed, review = attempts[-1], req["failure_review"]
    usage._fields(review, "attempt_sha256 review_sha256 reviewed_ns allow_retry")
    incident = failed["incident"]
    require(
        req["attempt_sha256"] == review["attempt_sha256"] == digest(failed)
        and review["allow_retry"] is True
        and usage._number(review["reviewed_ns"])
        and failed["end_ns"] < review["reviewed_ns"] <= now
        and req["request_sha256"] == incident["request_sha256"]
        and req["phase"] == incident["reprofile_phase"]
        and all(a["incident"]["run_id"] != req["run_id"] for a in attempts)
        and all(bound_sha(v) for k, v in req.items() if k.endswith("_sha256")),
        "unbound reprofile retry review, phase or clock",
    )
    recovery.incident.collector_api._protocol(
        req["run_id"],
        incident["runtime_sha256"],
        incident["treatment_sha256"],
        failed["devices"],
        1,
        1,
        2,
    )
    failed["review"] = deepcopy(review)
    require(
        type(screen) is dict and not recovery.META.intersection(screen),
        "missing original settled screen",
    )
    receipt = dict(screen, reprofile_failures_sha256=digest(attempts))
    require(digest(receipt) == req["receipt_sha256"], "different reviewed screening receipt")
    row = dict(
        request_sha256=req["request_sha256"],
        candidate=incident["treatment_sha256"],
        screen_usage=dict(by_arm=dict(treatment=dict(cards=failed["devices"]))),
    )
    seen = {
        parent[k] for k in ("clock_sha256", "hardware_sha256", "lease_sha256", "release_sha256")
    }
    recovery.verify(parent, row, seen, receipt)
    recovery.verify_chain(result["header"], result["leases"], result["screen_failures"])
    require(digest(result) == req["source_sha256"], "changed reviewed prefix")
    return result
