"""Reconcile released leases of incomplete fixed-batch attempts. No retry authority."""

import switch_rewrite_metrics as metrics
import switch_rewrite_usage as usage
from switch_trial import digest, require
from switch_tuning import bound_sha


SCHEMA = "switch-rewrite-failures/v1"
_REASONS = (
    "aborted",
    "timeout",
    "oom",
    "activation",
    "engine",
    "interrupted",
    "capture",
    "release",
)
_LIMIT = 1 << 63


def _claim(seen, pin):
    require(bound_sha(pin) and pin not in seen, "missing or reused failed-attempt evidence")
    seen.add(pin)


def _header(plan, failures):
    usage._fields(failures, "schema plan_sha256 clock_sha256 attempts reviews")
    rows, reviews = failures["attempts"], failures["reviews"]
    require(
        failures["schema"] == SCHEMA
        and failures["plan_sha256"] == digest(plan)
        and type(rows) is list
        and rows
        and type(reviews) is list
        and len(reviews) in (len(rows) - 1, len(rows)),
        "invalid failure ledger, attempt count or reviews",
    )
    return rows, reviews


def _history(plan, receipts, ledger, clock, history):
    require(
        type(plan) is dict
        and plan.get("scope") in ("fixture", "offline_engine")
        and type(receipts) in (list, tuple)
        and len(receipts) <= 4
        and bool(receipts) == (ledger is not None)
        and bool(receipts) == (history is not None),
        "need the successful prefix and its closed ledger",
    )
    if receipts:
        require(
            history["plan_sha256"] == digest(plan)
            and history["ledger_sha256"] == digest(ledger)
            and len(history["receipts"]) == len(receipts),
            "different verified usage history",
        )
        require(history["clock_sha256"] == clock, "successful and failed clocks differ")
        checks = history["section_checks"]
        pins = [row["receipt_sha256"] for row in history["receipts"]]
        activations = history["activations"]
        leases = ledger["leases"]
    else:
        metrics.check_stage(plan, metrics.CONTROL)
        checks, pins, activations, leases = [], [], [], []
    seen = {digest(plan), *pins}
    for spec in plan["arms"].values():
        seen.add(digest(spec))
        seen.update(v for k, v in spec.items() if k.endswith("_sha256") and bound_sha(v))
    for activation in activations:
        seen.update(activation[k] for k in ("sample_sha256", "activation_sha256", "lease_sha256"))
    if ledger is not None:
        seen.update((digest(ledger), ledger["receipts_sha256"]))
        seen.update(r["release_sha256"] for r in leases if "release_sha256" in r)
        seen.update(
            arm["sample_nonce"] for *_, arm in usage._arms(receipts) if "sample_nonce" in arm
        )

    # A failure can occur only in a gap between closed whole sections. A lease
    # spanning two successful sections already bills the entire intervening gap.
    windows = {}
    for step in range(min(len(receipts) + 1, 4)):
        if not plan["coverage" if step % 2 else "batches"]:
            break
        if step and not all(
            c["output_consistent"] and c["all_nonempty_stops"] for c in checks[:step]
        ):
            break
        if step >= 2 and not checks[0]["front_gate"]:
            break
        left = {a["lease_sha256"] for a in activations if a["receipt_index"] < step}
        right = {a["lease_sha256"] for a in activations if a["receipt_index"] >= step}
        if left & right:
            continue
        cut = len(left)
        prefix = digest(pins[:step])
        prior = digest(dict(ledger, receipts_sha256=prefix, leases=leases[:cut])) if step else None
        low = leases[cut - 1]["end_ns"] if cut else 0
        high = leases[cut]["start_ns"] if right else _LIMIT
        windows[step] = (prefix, prior, low, high)
        seen.add(prefix)
        if prior is not None:
            seen.add(prior)
    _claim(seen, clock)
    return windows, seen


def _schedule(plan, step):
    control = metrics.CONTROL if step < 2 else metrics.INCUMBENT
    names = (control, metrics.CANDIDATE)
    for batch in plan["coverage" if step % 2 else "batches"]:
        for i in range(plan["warmups"] + plan["repeats"]):
            for name in names if i % 2 == 0 else names[::-1]:
                yield batch["batch"], i, name


def _failed(plan, attempt, window, clock, seen, after):
    prefix, prior, low, high = window
    step = attempt["step"]
    failed = attempt["failed_ns"]
    leases = attempt["leases"]
    require(
        attempt["receipts_sha256"] == prefix
        and attempt["ledger_sha256"] == prior
        and attempt["reason"] in _REASONS
        and usage._number(failed)
        and type(leases) is list
        and leases,
        "failed section binding, reason or leases",
    )
    _claim(seen, attempt["failure_sha256"])
    spec = plan["arms"][metrics.CONTROL]
    schedule = _schedule(plan, step)
    total = 0
    cursor = max(after, low)
    for j, lease in enumerate(leases):
        usage._fields(
            lease,
            "lease_sha256 clock_sha256 hardware_sha256 devices start_ns end_ns released samples"
            + (" release_sha256" if isinstance(lease, dict) and "release_sha256" in lease else ""),
        )
        _claim(seen, lease["lease_sha256"])
        if "release_sha256" in lease:
            _claim(seen, lease["release_sha256"])
        start, end, cards = lease["start_ns"], lease["end_ns"], lease["devices"]
        require(
            lease["clock_sha256"] == clock
            and lease["hardware_sha256"] == spec["hardware_sha256"]
            and usage._number(cards)
            and cards >= spec["devices"]
            and lease["released"] is True,
            "failed lease clock, hardware, device count or release",
        )
        require(
            usage._number(start) and usage._number(end) and cursor <= start < end <= high,
            "failed lease overlaps, precedes its step or crosses a successful lease",
        )
        last = j == len(leases) - 1
        if last:
            require(start < failed < end, "failure outside final lease")
        samples = lease["samples"]
        require(type(samples) is list and (last or samples), "empty intermediate lease")
        for k, sample in enumerate(samples):
            usage._fields(sample, "batch round arm sample_sha256 activation_sha256")
            require(
                usage._number(sample["batch"])
                and usage._number(sample["round"])
                and (sample["batch"], sample["round"], sample["arm"]) == next(schedule, None),
                "failed activation order",
            )
            _claim(seen, sample["sample_sha256"])
            if sample["activation_sha256"] is None:
                require(last and k == len(samples) - 1, "missing prior activation identity")
            else:
                _claim(seen, sample["activation_sha256"])
        # Leases already include any partial work. Never add a group estimate.
        total += (end - start) * cards
        cursor = end
    return total, cursor


def verify(plan, receipts, ledger, failures, *, previous=None):
    """Audit the independent append-only failure journal, including historical attempts."""
    require(type(receipts) in (tuple, list) and len(receipts) <= 4, "expected a receipt prefix")
    history = usage.verify(plan, list(receipts), ledger) if receipts else None
    return _verified(plan, receipts, ledger, failures, history, previous=previous)


def _verified(plan, receipts, ledger, failures, history, *, previous=None):
    """Budget-only fast path. History must come from this call's usage.verify, never from input."""
    rows, reviews = _header(plan, failures)
    clock = failures["clock_sha256"]
    windows, seen = _history(plan, receipts, ledger, clock, history)
    sealed = 0
    if previous is not None:
        old, prior_reviews = _header(plan, previous)
        sealed = len(old)
        require(
            previous["clock_sha256"] == clock
            and sealed <= len(rows)
            and len(prior_reviews) <= len(reviews)
            and digest(old) == digest(rows[:sealed])
            and digest(prior_reviews) == digest(reviews[: len(prior_reviews)]),
            "cannot rewrite sealed failures or reviews",
        )
    items = []
    cursor = 0
    last_step = 0
    for i, attempt in enumerate(rows):
        usage._fields(
            attempt, "step receipts_sha256 ledger_sha256 failure_sha256 reason failed_ns leases"
        )
        step = attempt["step"]
        require(
            usage._number(step) and step in windows and step >= last_step,
            "unavailable, skipped or reordered failed section",
        )
        pin = digest(attempt)
        _claim(seen, pin)
        amount, cursor = _failed(plan, attempt, windows[step], clock, seen, cursor)
        reviewed = i < len(reviews)
        if reviewed:
            review = reviews[i]
            usage._fields(review, "attempt_sha256 review_sha256 reviewed_ns")
            _claim(seen, review["review_sha256"])
            at = review["reviewed_ns"]
            require(
                review["attempt_sha256"] == pin
                and usage._number(at)
                and cursor < at < windows[step][3],
                "review must follow release and precede the next run",
            )
            cursor = at + 1
        else:
            require(step == len(receipts), "successful retry lacks prior failure review")
        items.append(
            dict(
                step=step,
                attempt_sha256=pin,
                lease_count=len(attempt["leases"]),
                reason=attempt["reason"],
                reviewed=reviewed,
                card_ns=amount,
            )
        )
        last_step = step
    total = sum(x["card_ns"] for x in items)
    previous_ns = sum(x["card_ns"] for x in items[:sealed])
    return dict(
        schema="switch-rewrite-abort/v1",
        plan_sha256=failures["plan_sha256"],
        scope=plan["scope"],
        failures_sha256=digest(failures),
        previous_sha256=digest(previous) if previous is not None else None,
        clock_sha256=clock,
        unit="card_ns",
        failure_count=len(items),
        attempts=items,
        total_ns=total,
        previous_ns=previous_ns,
        incremental_ns=total - previous_ns,
        pending_review=len(reviews) < len(rows),
        retry_authorized=False,
        task_cost_evidence=False,
        service_evidence=False,
        device_requested=False,
        deployment_permitted=False,
    )
