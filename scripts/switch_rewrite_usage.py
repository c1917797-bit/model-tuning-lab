"""Reconcile closed, sequential resource leases with paired rewrite receipts offline."""

import switch_rewrite_metrics as metrics
from switch_trial import digest, require
from switch_tuning import bound_sha


_PARTS = ("load", "warmup", "measured", "release", "idle", "spare")


def _fields(row, names):
    require(type(row) is dict and row.keys() == set(names.split()), "usage ledger fields")


def _number(ns):
    return type(ns) is int and 0 <= ns < 2**63


def _claim(seen, value):
    require(bound_sha(value) and value not in seen, "missing or reused lease or clock identity")
    seen.add(value)


def _replay(plan, receipts):
    """Share one metrics state so the third receipt also follows the first tail."""
    require(type(receipts) is list and 1 <= len(receipts) <= 4, "expected a receipt prefix")
    require(
        type(plan) is dict and plan.get("scope") in ("fixture", "offline_engine"),
        "CPU diagnostics cannot establish card usage",
    )
    state = metrics._prepare(plan, metrics.CONTROL, "batches", None)
    if len(receipts) > 1:
        metrics.check_plan(plan, "coverage")
    pins, checks = [], []
    for i, raw in enumerate(receipts):
        primary = i % 2 == 0
        report = metrics._stage(
            plan,
            raw,
            metrics.CONTROL if i < 2 else metrics.INCUMBENT,
            "batches" if primary else "coverage",
            state,
            None if i < 2 else pins[0],
        )
        if i < 2 and len(receipts) > 2:
            require(
                report["front_gate"]
                if primary
                else report["output_consistent"] and report["all_nonempty_stops"],
                "unverified changeover gate",
            )
        pins.append(report["receipt_sha256"])
        checks.append(
            {k: report[k] for k in ("front_gate", "output_consistent", "all_nonempty_stops")}
        )
    return pins, state["seen"], checks


def _arms(receipts):
    for i, raw in enumerate(receipts):
        for batch in raw["batches"]:
            for j, pair in enumerate(batch["rounds"]):
                for arm in pair:
                    yield i, batch["batch"], j, arm


def _aggregate(rows):
    parts = {k: sum(r["parts_card_ns"][k] for r in rows) for k in _PARTS}
    return dict(card_ns=sum(parts.values()), parts_card_ns=parts)


def _charge(ref, stamp, lease, cursor, last, active, warmups):
    i, batch, j, arm = ref
    _fields(stamp, "sample_sha256 activation_sha256 start_ns ready_ns close_ns end_ns")
    sample, activation = arm["sample_sha256"], arm["activation_sha256"]
    require(
        stamp["sample_sha256"] == sample and stamp["activation_sha256"] == activation,
        "activation or sample order mismatch",
    )
    start, ready, close, end = times = [
        stamp[k + "_ns"] for k in ("start", "ready", "close", "end")
    ]
    groups = [(g["start_ns"], max(r["end_ns"] for r in g["requests"])) for g in arm["groups"]]
    require(
        all(map(_number, times))
        and cursor <= start <= ready <= groups[0][0]
        and groups[-1][1] <= close <= end <= lease["end_ns"],
        "lease or activation does not cover the group clock",
    )
    # One common batch clock, never a sum of overlapping per-request latencies.
    durations = [b - a for a, b in groups]
    elapsed = sum(durations)
    reserved = lease["devices"]
    # Charge the gap before each activation to that activation; close the final tail too.
    stop = lease["end_ns"] if last else end
    span = stop - cursor
    warmup = j < warmups
    parts = dict(
        load=(ready - start) * active,
        warmup=elapsed * active if warmup else 0,
        measured=0 if warmup else elapsed * active,
        release=(end - close) * active,
        idle=((start - cursor) + (close - ready - elapsed) + (stop - end)) * active,
        spare=span * (reserved - active),
    )
    require(min(parts.values()) >= 0 and sum(parts.values()) == span * reserved, "usage imbalance")
    return dict(
        receipt_index=i,
        batch=batch,
        round=j,
        arm=arm["name"],
        warmup=warmup,
        sample_sha256=sample,
        activation_sha256=activation,
        lease_sha256=lease["lease_sha256"],
        active_devices=active,
        reserved_devices=reserved,
        bill_from_ns=cursor,
        bill_until_ns=stop,
        group_ns=durations,
        group_card_ns=[active * duration for duration in durations],
        group_clock_sha256=digest(groups),
        card_ns=span * reserved,
        parts_card_ns=parts,
    )


def _account(plan, receipts, pins, ledger, identities):
    _fields(ledger, "schema plan_sha256 receipts_sha256 clock_sha256 leases")
    leases = ledger["leases"]
    require(
        ledger["schema"] == "switch-rewrite-ledger/v1"
        and ledger["plan_sha256"] == digest(plan)
        and ledger["receipts_sha256"] == digest(pins)
        and type(leases) is list
        and leases,
        "ledger plan, receipts or leases",
    )
    seen = identities.union(pins, {ledger["receipts_sha256"]})
    _claim(seen, ledger["clock_sha256"])
    spec = plan["arms"][metrics.CONTROL]
    active = spec["devices"]
    arms = iter(_arms(receipts))
    records, summaries, by_receipt = [], [], [[] for _ in receipts]
    previous_end = 0
    for lease in leases:
        _fields(
            lease,
            "lease_sha256 clock_sha256 hardware_sha256 devices start_ns end_ns activations"
            + (" release_sha256" if isinstance(lease, dict) and "release_sha256" in lease else ""),
        )
        _claim(seen, lease["lease_sha256"])
        if "release_sha256" in lease:
            _claim(seen, lease["release_sha256"])
        start, end, devices = lease["start_ns"], lease["end_ns"], lease["devices"]
        require(
            lease["clock_sha256"] == ledger["clock_sha256"]
            and lease["hardware_sha256"] == spec["hardware_sha256"]
            and _number(devices)
            and devices >= active,
            "lease clock, hardware or device count",
        )
        require(
            _number(start) and _number(end) and previous_end <= start < end,
            "overlap, open lease or clock reversal",
        )
        stamps = lease["activations"]
        require(type(stamps) is list and stamps, "empty lease")
        cursor = start
        for j, stamp in enumerate(stamps):
            ref = next(arms, None)
            require(ref is not None, "excess activation")
            item = _charge(ref, stamp, lease, cursor, j == len(stamps) - 1, active, plan["warmups"])
            records.append(item)
            by_receipt[ref[0]].append(item)
            cursor = stamp["end_ns"]
        info = _aggregate(records[-len(stamps) :])
        require(info["card_ns"] == (end - start) * devices, "lease mismatch")
        summaries.append(
            dict(
                lease_sha256=lease["lease_sha256"],
                active_devices=active,
                reserved_devices=devices,
                start_ns=start,
                end_ns=end,
                activations=len(stamps),
                **info,
            )
        )
        previous_end = end
    require(next(arms, None) is None, "missing activation")
    return dict(
        leases=summaries,
        activations=records,
        receipts=[
            dict(
                receipt_sha256=pin,
                section=raw["section"],
                control=raw["control"],
                warmup_ns=sum(row["card_ns"] for row in rows if row["warmup"]),
                measured_ns=sum(row["card_ns"] for row in rows if not row["warmup"]),
                **_aggregate(rows),
            )
            for pin, raw, rows in zip(pins, receipts, by_receipt)
        ],
        **_aggregate(records),
    )


def verify(plan, receipts, ledger, *, previous=None):
    """Audit the ordered receipt prefix. Supply the independently saved previous ledger to extend it."""
    pins, identities, checks = _replay(plan, receipts)
    data = _account(plan, receipts, pins, ledger, identities)
    previous_ns = 0
    if previous is not None:
        require(type(previous) is dict, "previous usage ledger")
        size = next(
            (i for i in range(1, len(pins)) if previous.get("receipts_sha256") == digest(pins[:i])),
            None,
        )
        require(size is not None, "previous receipts are not a strict prefix")
        old = _account(plan, receipts[:size], pins[:size], previous, identities)
        previous_ns = old["card_ns"]
        n = len(old["leases"])
        require(
            ledger["clock_sha256"] == previous["clock_sha256"]
            and n < len(data["leases"])
            and digest(previous["leases"]) == digest(ledger["leases"][:n]),
            "cannot reopen or rewrite a closed lease",
        )
    ns = data.pop("card_ns")
    wall = sum(x["end_ns"] - x["start_ns"] for x in data["leases"])
    span = data["leases"][-1]["end_ns"] - data["leases"][0]["start_ns"]
    return dict(
        schema="switch-rewrite-usage/v1",
        scope=plan["scope"],
        unit="card_ns",
        plan_sha256=ledger["plan_sha256"],
        ledger_sha256=digest(ledger),
        receipts_sha256=ledger["receipts_sha256"],
        clock_sha256=ledger["clock_sha256"],
        total_ns=ns,
        section_checks=checks,
        billed_wall_ns=wall,
        unleased_ns=span - wall,
        previous_sha256=digest(previous) if previous is not None else None,
        previous_ns=previous_ns,
        incremental_ns=ns - previous_ns,
        task_cost_evidence=False,
        service_evidence=False,
        deployment_permitted=False,
        device_requested=False,
        **data,
    )
