"""Reconcile only a fully released tail or an unused approval on the same ledger head."""

from copy import deepcopy
import json
from pathlib import Path

from switch_ascend_lease import _private
import switch_ascend_recovery as failed
from switch_query_rewrite import _load
import switch_reprofile_recovery as recovery
from switch_trial import digest, require
from switch_tuning import bound_sha


EXIT = "reprofile_exit"
RETRY = "reprofile_retry"


def seal(meter, lease, event):
    """Commit this join key atomically with the observed exit, before releasing the locks."""
    meter.state.pop(RETRY, None)
    meter.state[EXIT] = dict(
        index=meter.index + 1,
        registered=False,
        authorization=deepcopy(meter.request),
        source_sha256=digest(meter._source),
        receipt_sha256=meter.last_screen,
        lease_sha256=lease["lease_sha256"],
        **({"event": deepcopy(event)} if meter.grant["scope"] == "cpu_test" else {}),
    )


def register(meter, source):
    meter.state["source"] = deepcopy(source)
    meter.state[EXIT].update(index=meter.index + 1, registered=True)
    meter._save()
    meter.action = meter.child = meter.profile_event = None


def _idle(meter):
    meter._refresh()
    require(
        meter.active is None
        and meter.pending is None
        and meter.child is None
        and not meter.report()["pending"]
        and meter.initial is not None
        and (
            "baseline" not in meter.state
            or (
                meter.baseline_verified == meter.state["baseline"]["lease_sha256"]
                and meter._source["header"]["limit_ns"] > 0
            )
        )
        and "initial" not in meter.state,
        "unsettled lease or completed handoff",
    )


def _event(meter, audit_root, saved, pin):
    require(bound_sha(pin), "unbound private audit")
    if meter.audit_root is not None:
        require(
            audit_root is None or Path(audit_root).absolute() == Path(meter.audit_root).absolute(),
            "different private audit root",
        )
        audit_root = meter.audit_root
    if audit_root is None:
        require(meter.grant["scope"] == "cpu_test" and "event" in saved, "missing exit archive")
        return deepcopy(saved["event"])
    root = Path(audit_root).absolute()
    _private(root)
    path = root / (pin + ".json")
    require(path.is_file() and not path.is_symlink(), "missing original exit audit")
    event = _load(path)
    require(
        digest(event) == pin
        and path.read_bytes() == json.dumps(event, sort_keys=True, allow_nan=False).encode(),
        "changed original exit audit",
    )
    return event


def recover(meter, folder, request, prefix, previous, audit_root):
    """Replay the last exit without taking ownership of a process or calling finish again."""
    _idle(meter)
    saved = meter.state.get(EXIT)
    if saved is None:
        return None
    head = meter.head
    auth = saved["authorization"]
    record = meter.state["closed"][-1]
    require(
        RETRY not in meter.state
        and saved["index"] == meter.index
        and saved["lease_sha256"] == record["lease"]["lease_sha256"]
        and auth["request_sha256"] == digest(request)
        and auth["previous_sha256"] == previous
        and bound_sha(previous),
        "different released reprofile tail",
    )
    folder = Path(folder)
    require(
        not (folder / "paired.json").exists()
        and not (folder / "decision.json").exists()
        and not folder.is_symlink()
        and not (folder / "after").is_symlink()
        and not (folder / "after" / "receipt.json").is_symlink()
        and all(
            not (folder / name).is_symlink() and (folder / name).is_file()
            for name in (
                "request.json",
                "stream.json",
                "reprofile-start.json",
                "reprofile-incident.json",
            )
        )
        and digest(_load(folder / "request.json")) == digest(request),
        "incomplete or different reprofile originals",
    )
    event = _event(meter, audit_root, saved, record["proof_sha256"])
    prior = deepcopy(meter.state["source"])
    parent = prior["leases"][-1]
    if saved["registered"]:
        require(recovery.waiting(parent), "different registered failure")
        parent[recovery.FAILURES].pop()
        if not parent[recovery.FAILURES]:
            del parent[recovery.FAILURES]
    screen = None
    if auth["action"] == "screen_and_reprofile":
        screen = parent
        expected = dict(prefix, leases=[*prefix["leases"], parent])
        paid = meter.state["closed"][-2]
        require(
            paid["purpose"] == "screen"
            and paid["owner"]["request_sha256"] == digest(auth)
            and all(parent[k] == v for k, v in paid["lease"].items())
            and recovery.FAILURES not in parent,
            "different paid screen",
        )
    else:
        expected = prefix
        require(
            auth["action"] == "reprofile_only"
            and auth["source_sha256"] == digest(prefix)
            and auth["receipt_sha256"] == saved["receipt_sha256"],
            "different reviewed retry prefix",
        )
    require(digest(expected) == digest(prior) == saved["source_sha256"], "changed screen prefix")
    source, closed, event = failed.rebuild(
        meter, folder, prior, auth, event, saved["receipt_sha256"], live=False
    )
    _idle(meter)
    require(head == meter.head, "settlement changed during exit replay")
    if saved["registered"]:
        require(digest(source) == digest(meter.state["source"]), "changed registered failure")
    else:
        register(meter, source)
    return dict(authorization=deepcopy(auth), screen=screen, closed=closed, event=event)


def pending(meter, request_sha256, previous_sha256, now):
    """An existing approval is reusable only until its first child starts."""
    _idle(meter)
    saved = meter.state.get(RETRY)
    if saved is None:
        return None
    meter.guard()
    auth = saved["authorization"]
    source = deepcopy(meter.state["source"])
    attempt = source["leases"][-1][recovery.FAILURES][-1]
    last = meter.state["closed"][-1]
    archive = saved["exit"]
    head = meter.head
    require(
        EXIT not in meter.state
        and saved["index"] == meter.index
        and archive
        and archive["registered"] is True
        and archive["index"] + 1 == meter.index
        and archive["lease_sha256"] == last["lease"]["lease_sha256"] == digest(last["owner"])
        and last["owner"]["request_sha256"] == digest(archive["authorization"])
        and last["owner"]["grant_sha256"] == meter.pin
        and archive["source_sha256"] == attempt["prior_sha256"]
        and saved["approved_sha256"] == digest(auth)
        and auth["review_sha256"] == meter.grant["review_sha256"]
        and auth["request_sha256"] == request_sha256
        and auth["previous_sha256"] == previous_sha256
        and last["purpose"] == "reprofile"
        and all(attempt[k] == v for k, v in last["lease"].items())
        and digest(attempt["review"]) == digest(auth["failure_review"]),
        "stale or different reprofile approval",
    )
    event = _event(meter, None, archive, last["proof_sha256"])
    closed = dict(
        last["lease"],
        prior_sha256=attempt["prior_sha256"],
        incident_sha256=attempt["incident"]["incident_sha256"],
    )
    failed.verify_failure(
        event, closed, attempt["incident"], archive["authorization"], grant=meter.grant
    )
    attempt["review"] = None
    reviewed = failed.reviewed(source, auth, now, meter.state.get("screen_receipt"))
    _idle(meter)
    meter.guard()
    require(
        head == meter.head and digest(reviewed) == digest(meter.state["source"]),
        "changed retry source",
    )
    return deepcopy(auth)
