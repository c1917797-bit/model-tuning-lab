"""Audit one optional reprofile after the screening lease has been released."""

import math

import switch_hypic_mix as mix
import switch_rewrite_usage as usage
from switch_screen_usage import _quantity
from switch_trial import digest, require
from switch_tuning import bound_sha


def verify(lease, row, seen, receipt=None):
    """Check a child of a verified screening lease and claim its three new identities."""
    if "reprofile" not in lease:
        require(
            receipt is None
            or not {
                "after_profile_sha256",
                "synchronization",
                "reprofile_phase",
                "after_attribution_sha256",
            }.intersection(receipt),
            "missing reprofile lease",
        )
        return None
    child = lease["reprofile"]
    usage._fields(
        child,
        "lease_sha256 release_sha256 hardware_sha256 clock_sha256 devices "
        "start_ns end_ns request_sha256 after_profile_sha256 reprofile_phase",
    )
    start, end, cards = child["start_ns"], child["end_ns"], child["devices"]
    require(
        all(usage._number(v) for v in (start, end, cards))
        and lease["end_ns"] <= start < end
        and cards == row["screen_usage"]["by_arm"]["treatment"]["cards"] > 0
        and all(
            bound_sha(child[k]) and child[k] == lease[k]
            for k in ("hardware_sha256", "clock_sha256")
        )
        and bound_sha(child["request_sha256"])
        and child["request_sha256"] == row["request_sha256"]
        and child["reprofile_phase"] in ("prefill", "decode"),
        "different reprofile clock, hardware, request, phase or topology",
    )
    if receipt is not None:
        if "synchronization" in receipt:
            data = receipt["synchronization"]
            require(
                type(data) is dict
                and digest(data) == child["after_profile_sha256"]
                and data.get("lease_sha256") == child["lease_sha256"],
                "unbound synchronized profile",
            )
        require(
            all(
                receipt.get(k) == child[k]
                for k in ("request_sha256", "after_profile_sha256", "reprofile_phase")
            ),
            "different reprofile receipt",
        )
    fresh = set()
    reserved = {
        lease["lease_sha256"],
        lease["release_sha256"],
        child["hardware_sha256"],
        child["clock_sha256"],
        child["request_sha256"],
    }
    for key in ("lease_sha256", "release_sha256", "after_profile_sha256"):
        usage._claim(fresh, child[key])
    require(fresh.isdisjoint(seen) and fresh.isdisjoint(reserved), "reused reprofile identity")
    seen.update(fresh)
    return child


def admission(case, request, updated, settle_reprofile):
    """Protect the winning validation or the next screen plus its own validation."""
    from switch_screen_budget import terminal_ns

    decision = updated["decision"]
    action = decision["action"]
    budget = decision["screen_budget"]
    if (
        updated["observations"][-1]["hard_failures"]
        or mix.missed(updated["observations"][-1])
        or budget["overrun_ns"]
        or action not in ("screen", "screening_pass")
    ):
        return dict(reason="screen_stopped", screen_action=action)
    seconds = _quantity(case["price"].get("reprofile_s", 0))
    if not seconds:
        return dict(reason="missing_reprofile_quote")
    cfg = request["treatment"]
    quote = math.ceil(seconds * cfg["tp"] * cfg["dp"] * cfg["pp"] * 10**9)
    state = budget["settlement"]
    extra = max(0, state["actual_ns"][-1] + quote - state["charged_ns"][-1])
    validation = decision["rewrite_validation"]
    # For action=screen, available_ns has already deducted the next screen.
    free = validation["available_ns"] - terminal_ns(validation)
    data = dict(quote_ns=quote, extra_ns=extra, free_ns=free)
    if extra > free:
        return dict(data, reason="insufficient_reprofile_budget")
    if not callable(settle_reprofile):
        return dict(data, reason="missing_reprofile_settlement")
    return dict(data, reason=None)


def extension(closed, previous_pin):
    """Require the final lease's new child to be the only change to a pinned source."""
    require(type(closed) in (tuple, list) and len(closed) == 2, "missing reprofile settlement")
    source, pin = closed
    require(
        type(source) is dict
        and type(source.get("leases")) is list
        and source["leases"]
        and type(source["leases"][-1]) is dict
        and type(source["leases"][-1].get("reprofile")) is dict
        and digest(source) == pin,
        "incomplete reprofile settlement",
    )
    leases = source["leases"]
    last = {key: value for key, value in leases[-1].items() if key != "reprofile"}
    require(
        digest(dict(source, leases=[*leases[:-1], last])) == previous_pin,
        "reprofile settlement changed the closed screen allocation",
    )
    return source, pin
