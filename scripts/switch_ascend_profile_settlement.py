"""Verify one already charged, successful reprofile before binding it to a paid screen."""

from copy import deepcopy

import switch_ascend_recovery as failed
import switch_ascend_resume as resume
import switch_profile_feedback as feedback
import switch_reprofile_recovery as recovery
from switch_trial import digest, require
from switch_tuning import bound_sha


def settle(meter, request, receipt):
    """No new charge. A release certificate alone does not mean collection succeeded."""
    meter._refresh()
    try:
        saved = meter.state[resume.EXIT]
        require(
            meter.child
            and meter.profile_event
            and meter.active is None
            and meter.pending is None
            and not meter.report()["pending"]
            and meter.head == meter.admission_head
            and meter.action == meter.request["action"]
            and saved["registered"] is False
            and saved["receipt_sha256"] == meter.last_screen
            and digest(saved["authorization"]) == digest(meter.request)
            and meter.state["closed"][-1]["owner"]["pid"] == meter.pid
            and digest(meter.child) == digest(meter.state["closed"][-1]["lease"]),
            "different live reprofile settlement",
        )
        source = _verify(meter, request, receipt, meter._source, meter.profile_event)
    except (AttributeError, IndexError, KeyError, TypeError, ArithmeticError) as exc:
        raise ValueError("malformed completed reprofile settlement") from exc
    _register(meter, source, receipt)
    return source, digest(source)


def _register(meter, source, receipt):
    meter.state["source"] = deepcopy(source)
    meter.state[resume.EXIT].update(
        index=meter.index + 1, registered=True, paired_sha256=digest(receipt)
    )
    meter._save()
    meter.action = meter.child = meter.profile_event = None


def recover(meter, request, receipt, prefix, previous_sha256, *, commit=False):
    """Rebuild only the released tail, even if its owner exited before the cycle journal."""
    resume._idle(meter)
    head = meter.head
    require(type(commit) is bool and meter.action is None, "invalid or overlapping recovery")
    try:
        saved = meter.state[resume.EXIT]
        auth = saved["authorization"]
        registered = saved["registered"]
        require(
            auth["previous_sha256"] == previous_sha256
            and bound_sha(previous_sha256)
            and type(registered) is bool
            and ("paired_sha256" in saved) == registered
            and (not registered or saved["paired_sha256"] == digest(receipt)),
            "different paired receipt or authorization prefix",
        )
        prior = deepcopy(meter.state["source"])
        if registered:
            prior["leases"][-1].pop("reprofile")
        screen = _screen(meter, request, prior, prefix, auth)
        event = resume._event(meter, None, saved, meter.state["closed"][-1]["proof_sha256"])
        source = _verify(meter, request, receipt, prior, event)
        require(
            not registered or digest(source) == digest(meter.state["source"]),
            "changed registered reprofile",
        )
    except (AttributeError, IndexError, KeyError, TypeError, ArithmeticError) as exc:
        raise ValueError("missing or malformed successful reprofile tail") from exc
    resume._idle(meter)
    require(meter.head == head, "settlement changed during successful reprofile replay")
    if commit and not registered:
        _register(meter, source, receipt)
    return dict(authorization=deepcopy(auth), screen=screen, closed=(source, digest(source)))


def _screen(meter, request, prior, prefix, auth):
    """Check the charged screen and every intervening failure against the same paid ledger."""
    parent = prior["leases"][-1]
    failures = parent.get(recovery.FAILURES, [])
    closed = meter.state["closed"]
    charges = closed[-len(failures) - 2 : -1]
    before = dict(prior, leases=prior["leases"][:-1])
    require(
        digest(before) == request["screen_prefix_sha256"]
        and len(charges) == len(failures) + 1
        and charges[0]["purpose"] == "screen"
        and all(row["purpose"] == "reprofile" for row in charges[1:]),
        "different prior screen or interrupted reprofile count",
    )
    for paid, slot in zip(charges, [parent, *failures]):
        lease, owner = paid["lease"], paid["owner"]
        require(
            paid["purpose"] == owner["purpose"]
            and owner["grant_sha256"] == meter.pin
            and lease["lease_sha256"] == digest(owner)
            and lease["clock_sha256"] == meter.clock_sha256
            and lease["hardware_sha256"] == meter.grant["hardware_sha256"]
            and lease["start_ns"] == owner["start_ns"] < lease["end_ns"]
            and lease["release_sha256"]
            == digest([digest(owner), paid["proof_sha256"], lease["end_ns"]])
            and digest(lease) == digest({k: slot[k] for k in recovery.SLOT.split()}),
            "different paid screening or failed lease",
        )
    if auth["action"] == "screen_and_reprofile":
        require(
            not failures
            and digest(before) == digest(prefix)
            and charges[0]["owner"]["request_sha256"] == digest(auth),
            "different paid screen prefix or permission",
        )
        return deepcopy(parent)
    require(
        auth["action"] == "reprofile_only"
        and failures
        and digest(prior) == digest(prefix) == auth["source_sha256"]
        and digest(failures[-1]["review"]) == digest(auth["failure_review"]),
        "different reviewed reprofile prefix",
    )
    # The independent review had to be valid before this lease began.
    pending = deepcopy(prior)
    pending["leases"][-1][recovery.FAILURES][-1]["review"] = None
    checked = failed.reviewed(
        pending, auth, closed[-1]["lease"]["start_ns"] - 1, meter.state["screen_receipt"]
    )
    require(digest(checked) == digest(prior), "different replayed retry approval")
    return None


def _verify(meter, request, receipt, source, event):
    saved = meter.state[resume.EXIT]
    auth, last_screen = saved["authorization"], saved["receipt_sha256"]
    record = meter.state["closed"][-1]
    owner, child = record["owner"], record["lease"]
    require(
        auth["action"] in ("screen_and_reprofile", "reprofile_only")
        and auth["review_sha256"] == meter.grant["review_sha256"]
        and digest(request) == auth["request_sha256"] == receipt["request_sha256"]
        and request["step"] == len(source["leases"]) - 1
        and "reprofile" not in source["leases"][-1]
        and receipt["reprofile_phase"] in ("prefill", "decode")
        and event["run_id"] == auth["run_id"]
        and "overlap_failure_sha256" not in event
        and bound_sha(receipt["after_profile_sha256"])
        and event.get("after_profile_sha256") == receipt["after_profile_sha256"],
        "missing completed profile or different post-screen evidence",
    )
    require(
        saved["index"] == meter.index
        and resume.RETRY not in meter.state
        and saved["source_sha256"] == digest(source)
        and digest(auth) == owner["request_sha256"]
        and record["purpose"] == owner["purpose"] == "reprofile"
        and type(owner["pid"]) is int
        and owner["pid"] > 0
        and owner["grant_sha256"] == meter.pin == digest(meter.grant)
        and child["clock_sha256"] == meter.clock_sha256
        and child["hardware_sha256"] == meter.grant["hardware_sha256"]
        and child["devices"] == len(meter.grant["resources"])
        and owner["start_ns"] == child["start_ns"] < child["end_ns"]
        and recovery.cursor(source["leases"][-1]) <= child["start_ns"]
        and saved["lease_sha256"] == child["lease_sha256"] == digest(owner)
        and record["proof_sha256"] == digest(event)
        and child["release_sha256"] == digest([digest(owner), digest(event), child["end_ns"]]),
        "different released reprofile lease or audit",
    )
    screen = meter.state["screen_receipt"]
    screen_pin = digest(screen)
    attempts = source["leases"][-1].get(recovery.FAILURES, [])
    retry = auth["action"] == "reprofile_only"
    require(
        bool(attempts) == retry
        and recovery.PENDING not in receipt
        and (recovery.PIN in receipt) == retry
        and digest(recovery.raw(receipt)) == screen_pin
        and (
            not retry
            or (
                receipt["reprofile_phase"] == auth["phase"]
                and auth["source_sha256"] == digest(source)
                and receipt[recovery.PIN] == digest(attempts)
                and all(a["incident"]["stream_sha256"] == screen_pin for a in attempts)
                and auth["receipt_sha256"]
                == last_screen
                == digest(dict(screen, reprofile_failures_sha256=digest(attempts)))
            )
        )
        and (retry or screen_pin == last_screen),
        "different paid screening receipt or review",
    )
    runtime, treatment, count = recovery.incident._stream(screen, digest(request), request)
    ranks, exports, exits = event["activations"], event["exports"], event["releases"]
    require(
        count == child["devices"] == len(ranks) == len(exports)
        and len(exits) == len({row["release_sha256"] for row in exits}) == count + 1
        and all(
            row["run_id"] == event["run_id"]
            and row["released"] is True
            and bound_sha(row["release_sha256"])
            for row in exits
        )
        and len({r["activation_sha256"] for r in ranks}) == count
        and bound_sha(ranks[0]["clock_sha256"])
        and len({r["csv_sha256"] for r in exports}) == count
        and all(
            rank["identity_sha256"] == runtime
            and rank["treatment_sha256"] == treatment
            and rank["clock_sha256"] == ranks[0]["clock_sha256"]
            and rank["profiling"] is False
            and bound_sha(rank["activation_sha256"])
            and type(rank["rank"]) is type(proof["rank"]) is int
            and rank["rank"] == proof["rank"] == i
            and rank["run_id"] == proof["run_id"] == event["run_id"]
            and proof["activation_sha256"]
            == rank["activation_sha256"]
            == exits[i]["activation_sha256"]
            and proof["closed"] is True
            and bound_sha(proof["csv_sha256"])
            for i, (rank, proof) in enumerate(zip(ranks, exports))
        ),
        "missing or different completed worker exports",
    )
    require(
        ("layout" in event) == (feedback.KEY in receipt),
        "missing or unexpected synchronized profile",
    )
    if "layout" in event:
        layout = event["layout"]
        recovery.incident.collector_api._layout(
            dict(treatment_sha256=treatment, expected_ranks=count), layout
        )
        feedback.validate(receipt[feedback.KEY], receipt["after_profile_sha256"], layout=layout)
        require(
            layout["lease_sha256"] == child["lease_sha256"]
            and layout["grant_sha256"] == meter.pin
            and layout["resources"] == meter.grant["resources"]
            and layout["clock_sha256"] == ranks[0]["clock_sha256"]
            and all(
                rank["activation_sha256"] == observed["activation_sha256"]
                and rank["device"] == observed["device"]
                and (
                    "worker_sha256" not in rank
                    or rank["worker_sha256"] == observed["worker_sha256"]
                )
                for rank, observed in zip(layout["ranks"], ranks)
            ),
            "different completed profiling allocation",
        )
    updated = deepcopy(source)
    updated["leases"][-1]["reprofile"] = dict(
        child,
        request_sha256=digest(request),
        reprofile_phase=receipt["reprofile_phase"],
        after_profile_sha256=receipt["after_profile_sha256"],
    )
    return updated
