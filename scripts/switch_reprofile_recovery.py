"""Reconcile failed, independently leased post-screen captures before further draws."""

import argparse
from pathlib import Path

import switch_reprofile_incident as incident
from switch_joint_contract import activation_settings
import switch_rewrite_usage as usage
from switch_trial import digest, require
from switch_tuning import bound_sha

FAILURES = "reprofile_failures"
PIN = "reprofile_failures_sha256"
PENDING = "reprofile_pending"
SLOT = "lease_sha256 release_sha256 hardware_sha256 clock_sha256 start_ns end_ns devices"
META = {
    PIN,
    PENDING,
    "after_profile_sha256",
    "after_attribution_sha256",
    "reprofile_phase",
    "synchronization",
}


def raw(receipt):
    return {k: v for k, v in receipt.items() if k not in META}


def failed_ns(parent):
    return sum((r["end_ns"] - r["start_ns"]) * r["devices"] for r in parent.get(FAILURES, ()))


def waiting(parent):
    return bool(parent.get(FAILURES) and parent[FAILURES][-1]["review"] is None)


def cursor(parent):
    if "reprofile" in parent:
        return parent["reprofile"]["end_ns"]
    if parent.get(FAILURES):
        attempt = parent[FAILURES][-1]
        return attempt["end_ns"] if waiting(parent) else attempt["review"]["reviewed_ns"] + 1
    return parent["end_ns"]


def mark(request, receipt, run_id, phase, source_pin):
    return dict(
        schema="switch-reprofile-start/v1",
        request_sha256=digest(request),
        receipt_sha256=digest(receipt),
        run_sha256=digest(["switch-reprofile-run/v1", run_id]),
        reprofile_phase=phase,
        source_sha256=source_pin,
    )


def retry_request(plan, history, source, run_id, phase):
    """Only rerun the previous capture. Never reissue a completed screen."""
    require(history and plan["requests"] and source["leases"], "missing failed capture")
    parent = source["leases"][-1]
    attempts = parent.get(FAILURES)
    require(
        attempts
        and not waiting(parent)
        and "reprofile" not in parent
        and attempts[-1]["review"]["allow_retry"],
        "missing reviewed retry",
    )
    require(
        all(
            a["incident"]["run_id"] != run_id and a["incident"]["reprofile_phase"] == phase
            for a in attempts
        ),
        "retry must use a fresh run and the same phase",
    )
    return plan["requests"][-1]


def retry_marker(directory, request, source):
    require(directory is not None, "reprofile retry requires a persistent attempt directory")
    stamp = len(source["leases"][-1][FAILURES])
    return Path(directory) / f"{digest(request)}.reprofile-{stamp}.attempt"


def reserve_retry(directory, request, source):
    target = retry_marker(directory, request, source)
    with target.open("x", encoding="ascii") as out:
        out.write(digest(source) + "\n")


def _identities(attempt):
    keys = list(incident.identities(attempt["incident"]))
    if attempt["review"] is not None:
        keys.append(attempt["review"]["review_sha256"])
    return keys


def proofs(parent):
    for attempt in parent.get(FAILURES, ()):
        yield from _identities(attempt)


def verify(parent, row, seen, receipt=None):
    """Independent review seals the exact charged attempt, including the release."""
    failures = parent.get(FAILURES, [])
    require(
        type(failures) is list and (FAILURES not in parent or failures),
        "invalid failed capture history",
    )
    if receipt is not None:
        require(
            PENDING not in receipt
            and (
                (PIN not in receipt and not failures)
                or (failures and receipt.get(PIN) == digest(failures))
            ),
            "missing or changed failed capture evidence",
        )
    after = parent["end_ns"]
    child = parent.get("reprofile")
    for index, attempt in enumerate(failures):
        usage._fields(attempt, SLOT + " incident prior_sha256 review")
        record = attempt["incident"]
        incident.verify(record, row["request_sha256"], None if receipt is None else raw(receipt))
        skew = (record["collector"] or {}).get("overlap_failure")
        if skew is not None:
            require(
                skew["layout"]["lease_sha256"] == attempt["lease_sha256"],
                "overlap failure belongs to another lease",
            )
        require(
            record["reprofile_phase"] == failures[0]["incident"]["reprofile_phase"]
            and (child is None or child["reprofile_phase"] == record["reprofile_phase"]),
            "changed retry phase",
        )
        start, end, cards = [attempt[k] for k in ("start_ns", "end_ns", "devices")]
        require(
            record["step"] == parent["step"]
            and bound_sha(attempt["prior_sha256"])
            and all(usage._number(v) for v in (start, end, cards))
            and after <= start < end
            and cards == record["devices"] == row["screen_usage"]["by_arm"]["treatment"]["cards"]
            and record["treatment_sha256"] == row.get("profile_treatment_sha256", row["candidate"])
            and all(attempt[k] == parent[k] for k in ("clock_sha256", "hardware_sha256")),
            "failed capture scope, order or lease mismatch",
        )
        review = attempt["review"]
        if review is None:
            require(index == len(failures) - 1 and child is None, "review required before retry")
            after = end
        else:
            usage._fields(review, "attempt_sha256 review_sha256 reviewed_ns allow_retry")
            require(
                review["attempt_sha256"] == digest(dict(attempt, review=None))
                and type(review["allow_retry"]) is bool
                and usage._number(review["reviewed_ns"])
                and review["reviewed_ns"] > end,
                "invalid failed capture review",
            )
            require(
                review["allow_retry"] or (index == len(failures) - 1 and child is None),
                "retry not independently reviewed",
            )
            after = review["reviewed_ns"] + 1
        for key in (attempt["lease_sha256"], attempt["release_sha256"], *_identities(attempt)):
            usage._claim(seen, key)
    if child is not None:
        require(child["start_ns"] >= after, "capture precedes failure review")
    return failures


def verify_chain(header, leases, screen_failures):
    """Bind each interruption to the allocation before that particular activation."""
    parent = leases[-1]
    prior = {k: v for k, v in parent.items() if k not in ("reprofile", FAILURES)}
    for index, attempt in enumerate(parent.get(FAILURES, ())):
        if index:
            prior[FAILURES] = parent[FAILURES][:index]
        require(
            attempt["prior_sha256"]
            == digest(
                dict(header=header, leases=[*leases[:-1], prior], screen_failures=screen_failures)
            ),
            "changed allocation before failed capture",
        )


def recover(folder, source, source_pin, closed, closed_pin, review=None):
    """Rebuild the annotated stream from immutable trial files. No device callbacks."""
    from switch_query_rewrite import _load as read

    require(
        bound_sha(source_pin)
        and source_pin == digest(source)
        and bound_sha(closed_pin)
        and closed_pin == digest(closed),
        "wrong recovery pins",
    )
    usage._fields(closed, SLOT + " incident_sha256 prior_sha256")
    request = read(folder / "request.json")
    stream = read(folder / "stream.json")
    record = read(folder / "reprofile-incident.json")
    require(
        closed["incident_sha256"] == record["incident_sha256"]
        and closed["prior_sha256"] == source_pin,
        "different incident or allocation",
    )
    receipt = {k: v for k, v in stream.items() if k != PENDING}
    incident.verify(record, digest(request), raw(receipt))
    require(
        stream.get(PENDING) is True
        and read(folder / "reprofile-start.json")
        == mark(request, receipt, record["run_id"], record["reprofile_phase"], source_pin),
        "different pending stream or capture",
    )
    path = folder / "after" / "receipt.json"
    require(
        digest(read(path) if path.exists() else None) == digest(record["collector"]),
        "changed collector evidence",
    )
    leases = source["leases"]
    require(
        type(leases) is list
        and len(leases) == request["step"] + 1
        and "reprofile" not in leases[-1],
        "recovery must extend the last screen",
    )
    parent = leases[-1]
    prior = parent.get(FAILURES, [])
    require(
        (not prior and PIN not in receipt) or (prior and receipt.get(PIN) == digest(prior)),
        "wrong preceding capture history",
    )
    attempt = dict(
        {k: v for k, v in closed.items() if k != "incident_sha256"}, incident=record, review=review
    )
    attempts = [*prior, attempt]
    parent = dict(parent, reprofile_failures=attempts)
    result = dict(source, leases=[*leases[:-1], parent])
    receipt = dict(receipt, reprofile_failures_sha256=digest(attempts))
    row = dict(
        request_sha256=digest(request),
        candidate=request["candidate"],
        profile_treatment_sha256=digest(activation_settings(request, request["treatment"])),
        screen_usage=dict(by_arm=dict(treatment=dict(cards=record["devices"]))),
    )
    verify(
        parent,
        row,
        {parent[k] for k in ("clock_sha256", "hardware_sha256", "lease_sha256", "release_sha256")},
        receipt,
    )
    verify_chain(result["header"], result["leases"], result["screen_failures"])
    return result, receipt, digest(dict(attempt, review=None))


def main(argv):
    from switch_query_rewrite import _load as read
    from switch_p0 import save
    import json

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    for k in ("screen-allocation", "closed"):
        cli.add_argument("--" + k, type=Path, required=True)
        cli.add_argument("--" + k + "-sha256", required=True)
    cli.add_argument("--review", type=Path)
    cli.add_argument("--review-sha256")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args(argv)
    review = read(args.review) if args.review else None
    require(
        (args.review is None and args.review_sha256 is None)
        or (review is not None and digest(review) == args.review_sha256),
        "different or missing review",
    )
    source, receipt, attempt = recover(
        args.folder,
        read(args.screen_allocation),
        args.screen_allocation_sha256,
        read(args.closed),
        args.closed_sha256,
        review,
    )
    args.out.mkdir(exist_ok=False)
    save(args.out / "allocation.json", source)
    save(args.out / "recovered.json", receipt)
    print(
        json.dumps(
            dict(
                screen_allocation_sha256=digest(source),
                attempt_sha256=attempt,
                pending_review=review is None,
                requires_joint_replay=True,
                device_requested=False,
                deployment_permitted=False,
            )
        )
    )
    return 0
