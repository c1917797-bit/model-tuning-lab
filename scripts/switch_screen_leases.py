"""Audit closed step leases after the joint decision and its rewrite handoff were replayed."""

import math

import switch_joint_contract as contract
import switch_rewrite_separation as separation
import switch_screen_reprofile as post
import switch_reprofile_recovery as recovery
from switch_rewrite_usage import _claim, _number
from switch_screen_usage import _quantity
from switch_trial import digest, require
from switch_tuning import bound_sha


def _fields(row, keys):
    require(type(row) is dict and row.keys() == set(keys.split()), "screen lease fields")


def _positive(value):
    return type(value) is int and value > 0


def duration(lease):
    """Total occupied card time, excluding any unleased gap before reprofile."""
    base = (lease["end_ns"] - lease["start_ns"]) * lease["devices"]
    if "reprofile" in lease:
        child = lease["reprofile"]
        base += (child["end_ns"] - child["start_ns"]) * child["devices"]
    return base


def _step(row, proofs, lease, charge):
    """Verify arm clocks separately. Extra occupied cards and idle time cannot cover short runs."""
    usage = row["screen_usage"]
    by_arm = usage["by_arm"]
    sides = ("control", "treatment")
    require(
        usage["schema"] == "switch-screen-usage/v1"
        and type(by_arm) is dict
        and by_arm.keys() == set(sides)
        and _positive(charge)
        and _positive(usage["charged_ns"])
        and _positive(usage["quoted_ns"])
        and _positive(usage["observed_floor_ns"])
        and type(usage["declared_overhead_ns"]) is int
        and usage["declared_overhead_ns"] >= 0
        and charge
        == usage["charged_ns"]
        == max(usage["quoted_ns"], usage["observed_floor_ns"] + usage["declared_overhead_ns"]),
        "screen usage price drift",
    )
    # Each fixed workload restarts with a paired AB warmup. A mixed trace
    # covers all workloads in one common window and has only one warmup pair.
    cells = 1 if "wall" in row else len(row["cells"])
    stamps = lease["activations"]
    require(
        cells > 0 and type(stamps) is list and len(stamps) == len(proofs),
        "missing screen activations",
    )
    repeats, extra = divmod(len(proofs), 2 * cells)
    require(not extra and 4 <= repeats <= 11, "invalid screen round count")
    clocks = {side: [0, 0] for side in sides}
    cursor = lease["start_ns"]
    for j, (stamp, (sample, ranks)) in enumerate(zip(stamps, proofs)):
        _fields(stamp, "sample_sha256 ranks_sha256 start_ns end_ns")
        start, end = stamp["start_ns"], stamp["end_ns"]
        turn = (j // 2) % repeats
        side = sides[(turn % 2) ^ (j % 2)]
        cards = len(ranks)
        require(
            stamp["sample_sha256"] == sample
            and stamp["ranks_sha256"] == digest(ranks)
            and cards == by_arm[side]["cards"]
            and cards <= lease["devices"]
            and _number(start)
            and _number(end)
            and cursor <= start < end <= lease["end_ns"],
            "screen activation order, topology or clock",
        )
        clocks[side][int(turn > 0)] += (end - start) * cards
        cursor = end
    total_floor = 0
    for side in sides:
        data = by_arm[side]
        floor, warmup = data["observed_floor_ns"], data["warmup_floor_ns"]
        warm, measured = clocks[side]
        require(
            _positive(data["cards"])
            and _positive(data["activations"])
            and _positive(warmup)
            and _positive(floor)
            and warmup <= floor
            and warm >= warmup
            and measured >= floor - warmup,
            "screen arm below warmup or measurement floor",
        )
        total_floor += floor
    # Ceil(a) + ceil(b) differs from ceil(a+b) by at most one nanosecond.
    require(0 <= total_floor - usage["observed_floor_ns"] <= 1, "screen observed floor drift")
    actual = duration(lease)
    failed = recovery.failed_ns(lease)
    return dict(
        step=lease["step"],
        actual_ns=actual + failed,
        screen_charge_ns=charge,
        charged_ns=max(actual, charge) + failed,
        **({"reprofile_failed_ns": failed} if failed else {}),
        activations=len(stamps),
        devices=lease["devices"],
    )


def _frame(lease, i, hardware, clock, seen, cursor):
    require(type(lease) is dict, "screen lease fields")
    _fields(
        lease,
        "step lease_sha256 release_sha256 clock_sha256 hardware_sha256 devices start_ns end_ns activations"
        + (" reprofile" if "reprofile" in lease else "")
        + (" reprofile_failures" if recovery.FAILURES in lease else ""),
    )
    _claim(seen, lease["lease_sha256"])
    _claim(seen, lease["release_sha256"])
    start, end = lease["start_ns"], lease["end_ns"]
    require(
        type(lease["step"]) is int
        and lease["step"] == i
        and lease["hardware_sha256"] == hardware
        and lease["clock_sha256"] == clock
        and _number(lease["devices"])
        and lease["devices"] > 0
        and _number(start)
        and _number(end)
        and cursor <= start < end,
        "screen lease hardware, step or clock",
    )


def _activation_floors(row, receipt, lease):
    """Use the verified receipt's original per-activation clock, including arrival offsets."""
    mixed = "wall" in row
    require(
        type(receipt) is dict
        and receipt.get("protocol") == (contract.ARRIVALS if mixed else contract.PROTOCOL)
        and receipt.get("candidate") == row["candidate"]
        and receipt.get("request_sha256") == row["request_sha256"]
        and receipt.get("scope") == row["scope"]
        and digest([receipt["protocol"], receipt["request_sha256"], receipt.get("cells")])
        == row["content_sha256"]
        and digest(separation.identities(receipt)) == row["evidence"],
        "different screen receipt or activation proofs",
    )
    stamps = iter(lease["activations"])
    for cell in receipt["cells"]:
        for pair in cell["pairs"]:
            for arm in pair:
                stamp = next(stamps)
                requests = arm["requests"]
                if mixed:
                    # The verified arrival clock already includes the dispatch delay in end_ms.
                    ms = max(
                        _quantity(r["arrival_ms"]) + _quantity(r["end_ms"])
                        for group in requests
                        for r in group
                    )
                else:
                    ms = max(_quantity(r["end_ms"]) for r in requests)
                require(
                    arm["released"] is True
                    and 0 < ms * 10**6 <= stamp["end_ns"] - stamp["start_ns"],
                    "screen below individual activation floor",
                )


def verify_step(request, row, proofs, lease, *, hardware_sha256, clock_sha256, receipt=None):
    """Account for one replayed, closed trial without requiring a winning decision."""
    require(
        _number(request.get("step"))
        and digest(request) == row["request_sha256"]
        and row["candidate"] == request["candidate"] == digest(request["treatment"])
        and type(proofs) is list
        and proofs
        and digest(proofs) == row["evidence"]
        and bound_sha(row["content_sha256"])
        and bound_sha(hardware_sha256),
        "different screen request or proofs",
    )
    usage = row["screen_usage"]
    for name in ("control", "treatment"):
        dims = [request[name][k] for k in ("tp", "dp", "pp")]
        data = usage["by_arm"][name]
        require(
            all(map(_positive, dims))
            and math.prod(dims) == data["cards"]
            and len(proofs) == 2 * data["activations"],
            "screen topology or count drift",
        )
    seen = {hardware_sha256, row["request_sha256"], row["evidence"], row["content_sha256"]}
    _claim(seen, clock_sha256)
    for sample, ranks in proofs:
        require(
            type(ranks) is dict and ranks and ranks.keys() == {str(j) for j in range(len(ranks))},
            "missing screen ranks",
        )
        _claim(seen, sample)
        for value in ranks.values():
            _claim(seen, value)
    _frame(lease, request["step"], hardware_sha256, clock_sha256, seen, 0)
    post.verify(lease, row, seen, receipt)
    recovery.verify(lease, row, seen, receipt)
    result = _step(row, proofs, lease, usage["charged_ns"])
    if receipt is not None:
        _activation_floors(row, receipt, lease)
    return dict(result, activation_floor_checked=receipt is not None)


def verify(plan, decision, ledger, *, executions):
    """Register only leases, atomically after checking the whole private ledger."""
    _fields(ledger, "schema plan_sha256 decision_sha256 clock_sha256 leases")
    rows = decision["observations"]
    selection = decision["decision"]
    budget = selection["screen_budget"]
    charges = budget["screen_charges_ns"]
    leases = ledger["leases"]
    require(
        plan["scope"] in ("fixture", "offline_engine")
        and decision["scope"] in ("offline", "service")
        and selection["action"] == "screening_pass"
        and budget["rewrite_reserved"] is True
        and ledger["schema"] == "switch-screen-leases/v1"
        and ledger["decision_sha256"] == digest(decision)
        and ledger["plan_sha256"] == digest(plan) == selection["rewrite_validation"]["plan_sha256"]
        and type(leases) is list
        and type(charges) is list
        and len(leases) == len(charges) == len(rows) > 0
        and rows[-1]["screening_pass"] is True
        and all(r["scope"] == decision["scope"] and r["hard_failures"] == [] for r in rows),
        "different or incomplete screen handoff",
    )
    hardware = plan["arms"]["new_native"]["hardware_sha256"]
    require(bound_sha(hardware), "missing screen hardware")
    seen = separation.screen(decision)
    seen.update([hardware, ledger["plan_sha256"], ledger["decision_sha256"]])
    _claim(seen, ledger["clock_sha256"])
    steps = []
    windows = []
    after_profiles = set()
    cursor = 0
    for i, (row, proofs, lease, charge) in enumerate(
        zip(rows, decision["screen_proofs"], leases, charges)
    ):
        _frame(lease, i, hardware, ledger["clock_sha256"], seen, cursor)
        windows.append(lease)
        child = post.verify(lease, row, seen)
        failed = recovery.verify(lease, row, seen)
        if failed:
            require(
                "settlement" in budget and not recovery.waiting(lease),
                "unreviewed or unbound failed reprofile",
            )
            windows.extend(failed)
            after_profiles.update(recovery.proofs(lease))
        if child is not None:
            require("settlement" in budget, "a reprofile requires a settled screen")
            windows.append(child)
            after_profiles.add(child["after_profile_sha256"])
        steps.append(_step(row, proofs, lease, charge))
        cursor = recovery.cursor(lease)
    require(
        _positive(budget["spent_ns"]) and budget["spent_ns"] == sum(charges), "screen total drift"
    )
    result = dict(
        schema="switch-screen-leases-report/v1",
        scope=decision["scope"],
        unit="card_ns",
        ledger_sha256=digest(ledger),
        clock_sha256=ledger["clock_sha256"],
        plan_sha256=ledger["plan_sha256"],
        decision_sha256=ledger["decision_sha256"],
        total_ns=sum(s["actual_ns"] for s in steps),
        charged_ns=sum(s["charged_ns"] for s in steps),
        steps=steps,
        service_evidence=False,
        device_requested=False,
        deployment_permitted=False,
    )
    executions._leases(windows)
    executions.ids.update(after_profiles)
    return result
