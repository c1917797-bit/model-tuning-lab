"""Reconcile the initial profile before drawing any paid screen or retry."""

from copy import deepcopy

from switch_screen_budget import limit_ns
from switch_trial import digest, require
from switch_tuning import bound_sha


def ceiling(grant, reserves):
    # Dispatch reprices a common native control for every candidate. A
    # standalone lease test may instead use an empty allocation without prices.
    if not reserves.get("entries"):
        require(grant["scope"] == "cpu_test", "missing baseline price book")
        return grant["limit_ns"]
    price = reserves["entries"][0]["plan"]["preflight"]["profiles"]["new"]["price"]
    return min(grant["limit_ns"], limit_ns(price))


def _opening(initial, cap, lease):
    paid = (lease["end_ns"] - lease["start_ns"]) * lease["devices"]
    source = deepcopy(initial)
    source["header"]["limit_ns"] = max(0, cap - paid)
    return source


def seal(meter, lease, event):
    """Publish the new empty head atomically with the paid baseline release."""
    meter.state["baseline"] = dict(
        initial_sha256=digest(meter.initial),
        limit_ns=meter.screen_limit,
        authorization=deepcopy(meter.request),
        run_id=event["run_id"],
        lease_sha256=lease["lease_sha256"],
        proof_sha256=digest(event),
        layout_sha256=digest(event.get("layout")),
        profile_sha256=event.get("after_profile_sha256"),
    )
    meter.state["source"] = _opening(meter.initial, meter.screen_limit, lease)


def opening(meter, initial):
    """Rebuild the post-baseline prefix from the first lease, never the latest balance."""
    proof = meter.state["baseline"]
    record = meter.state["closed"][0]
    owner, lease = record["owner"], record["lease"]
    auth, cap = proof["authorization"], proof["limit_ns"]
    require(
        proof["initial_sha256"] == digest(initial)
        and type(cap) is int
        and 0 <= cap <= meter.grant["limit_ns"]
        and auth["action"] == record["purpose"] == owner["purpose"] == "baseline"
        and auth["review_sha256"] == meter.grant["review_sha256"]
        and owner["request_sha256"] == digest(auth)
        and owner["grant_sha256"] == meter.pin
        and digest(owner) == lease["lease_sha256"] == proof["lease_sha256"]
        and record["proof_sha256"] == proof["proof_sha256"]
        and lease["release_sha256"]
        == digest([digest(owner), record["proof_sha256"], lease["end_ns"]])
        and lease["clock_sha256"] == meter.clock_sha256
        and lease["hardware_sha256"] == meter.grant["hardware_sha256"]
        and lease["devices"] == len(meter.grant["resources"])
        and owner["start_ns"] == lease["start_ns"] < lease["end_ns"],
        "different baseline authorization, allocation or release",
    )
    return _opening(initial, cap, lease)


def reconcile(meter, allocation, observed):
    meter._refresh()
    initial, pin = allocation
    proof = meter.state.get("baseline")
    require(
        proof
        and meter.active is None
        and meter.pending is None
        and not meter.report()["pending"]
        and digest(initial) == pin == digest(meter.initial),
        "need the original allocation and a released baseline",
    )
    source = opening(meter, initial)
    plan = observed["plan"]
    layout = observed.get("layout")
    require(
        source["header"] == meter._source["header"]
        and observed["schema"] == "switch-reprofile/v1"
        and observed["status"] == "collected"
        and observed["receipt_sha256"]
        == digest({k: v for k, v in observed.items() if k != "receipt_sha256"})
        and plan["run_id"] == proof["run_id"]
        and plan["expected_ranks"] == len(meter.grant["resources"])
        and plan["identity_sha256"] == proof["authorization"]["runtime_sha256"]
        and digest(layout) == proof["layout_sha256"]
        and (layout is None or layout["lease_sha256"] == proof["lease_sha256"])
        and bound_sha(observed["profile"]["evidence_sha256"])
        and proof["profile_sha256"] == observed["profile"]["evidence_sha256"],
        "different baseline capture or screening balance",
    )
    meter.baseline_verified = proof["lease_sha256"]
    return source, digest(source)


def recover(meter, allocation, observed, authorization):
    """Only join the first paid lease to its original exit audit and capture."""
    from switch_ascend_resume import _event

    meter._refresh()
    proof = meter.state.get("baseline")
    if not proof:
        return None
    head = meter.head
    require(
        len(meter.state["closed"]) == 1
        and not meter.state["source"]["leases"]
        and not meter.state["source"]["screen_failures"]
        and "initial" not in meter.state
        and meter.child is None
        and digest(proof["authorization"]) == digest(authorization),
        "different baseline approval or later leases",
    )
    event = _event(meter, None, proof, proof["proof_sha256"])
    require(
        digest(event) == proof["proof_sha256"]
        and event["run_id"] == proof["run_id"]
        and event.get("after_profile_sha256") == proof["profile_sha256"]
        and digest(event.get("layout")) == proof["layout_sha256"]
        and [row["csv_sha256"] for row in event["exports"]] == observed["raw_sha256"],
        "different baseline exit or exports",
    )
    reconcile(meter, allocation, observed)
    require(meter.head == head, "baseline settlement changed during recovery")
    return observed["receipt_sha256"]
