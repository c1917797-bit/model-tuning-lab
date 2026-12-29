"""Durable, redacted profiling attempts. A callback release is not a resource bill."""

from contextlib import contextmanager
import json
import os

import switch_query_rewrite as workload
import switch_rewrite_capture as capture
import switch_rewrite_usage as leases
from switch_trial import digest, require
from switch_tuning import bound_sha

FILE = "rewrite-profile-events.jsonl"
SCHEMA = "switch-rewrite-profile-journal/v1"
BILL = "switch-rewrite-profile-leases/v1"


@contextmanager
def journal(root, pin, clock, *, history=None):
    """Claim the private run directory before activating anything. Never truncate or resume."""
    require(bound_sha(clock) and clock != pin, "need an independent host clock identity")
    with (root / FILE).open("x", encoding="utf-8", newline="\n") as out:
        log = _Journal(out)
        if history:
            log.identities.update(history.seen)
        log.write(
            "header",
            schema=SCHEMA,
            request_sha256=pin,
            clock_sha256=clock,
            **({"history_sha256": history.pin} if history else {}),
        )
        yield log


class _Journal:
    def __init__(self, out):
        self.out = out
        self.events = []
        self.pending = None
        self.identities = set()

    def write(self, kind, **fields):
        prior = digest(self.events[-1]) if self.events else None
        row = dict(kind=kind, prior_sha256=prior, **fields)
        self.out.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        self.out.flush()
        os.fsync(self.out.fileno())
        self.events.append(row)

    def track(self, activate, plan, index, start):
        self.pending = None

        @contextmanager
        def observed(name, spec, sample):
            leases._claim(self.identities, sample)
            self.write("begin", index=index, started_ns=start, sample_sha256=sample)
            arm = digest(spec)
            settings = plan["preflight"]["settings_sha256"][name]
            with activate(name, spec, sample) as (active, generate):
                proof = capture._proof(active, sample, arm, False, settings, "msprof")
                leases._claim(self.identities, proof)
                self.write("active", activation_sha256=proof)
                self.pending = (active, sample, arm, settings, proof)
                yield active, generate

        return observed

    def stop(self, reason, now):
        # The engine may have drained in __exit__ after a failed stream. Never
        # infer resource release from exception time, a timeout or a missing key.
        if self.pending and self.events[-1]["kind"] == "active":
            active, sample, arm, settings, proof = self.pending
            try:
                released = capture._proof(active, sample, arm, True, settings, "msprof") == proof
            except (TypeError, ValueError):
                released = False
            if released:
                self.write("release", released_ns=now)
        if reason == "capture":
            kind = self.events[-1]["kind"]
            if kind == "begin":
                reason = "activation"
            elif kind == "active":
                reason = "unconfirmed_release"
        self.write("stop", reason=reason, observed_ns=now)


def read(root):
    with (root / FILE).open("r", encoding="utf-8") as src:
        return [json.loads(line, object_pairs_hook=workload._unique) for line in src]


def _event(row, keys):
    leases._fields(row, "kind prior_sha256 " + keys)


def _records(rows, records):
    require(type(records) is list and len(rows) == len(records), "profile journal length drift")
    for item, rec in zip(rows, records):
        require(
            item["record_sha256"] == digest(rec)
            and item["started_ns"] == rec["started_ns"]
            and item["released_ns"] == rec["released_ns"]
            and item["sample_sha256"] == rec["arm"]["sample_sha256"]
            and item["activation_sha256"] == rec["arm"]["activation_sha256"],
            "profile journal does not match the collected records",
        )


def _settle(req, events, rows, ledger, seen, prior, after):
    """Account for spare cards, export gaps in a shared lease and delayed cleanup once."""
    leases._fields(ledger, "schema journal_sha256 clock_sha256 leases")
    clock = events[0]["clock_sha256"]
    require(
        ledger["schema"] == BILL
        and ledger["clock_sha256"] == clock
        and ledger["journal_sha256"] == digest(events)
        and type(ledger["leases"]) is list
        and ledger["leases"],
        "wrong profile lease ledger or journal",
    )
    i = cursor = actual = reserved = deficit = 0
    remaining = req["quoted_ns"]
    for lease in ledger["leases"]:
        leases._fields(
            lease,
            "lease_sha256 release_sha256 hardware_sha256 clock_sha256 devices "
            "start_ns end_ns released samples",
        )
        for field in ("lease_sha256", "release_sha256"):
            leases._claim(seen, lease[field])
        begin, end, devices = (lease[k] for k in ("start_ns", "end_ns", "devices"))
        samples = lease["samples"]
        require(
            lease["clock_sha256"] == clock
            and lease["released"] is True
            and all(leases._number(x) for x in (begin, end, devices))
            and cursor <= begin < end
            and (not after or begin > after)
            and type(samples) is list
            and samples
            and i + len(samples) <= len(rows),
            "open, overlapping or excess profile lease",
        )
        quoted = 0
        for sample in samples:
            item = rows[i]
            spec = req["plan"]["arms"][item["arm"]]
            require(
                sample == item["sample_sha256"]
                and lease["hardware_sha256"] == spec["hardware_sha256"]
                and devices >= spec["devices"]
                and begin <= item["started_ns"] < end
                and item["observed_until_ns"] <= end,
                "profile lease does not cover its sample, hardware or release",
            )
            # The next draw must still fund the whole remaining schedule.
            # Include idle time already spent in the current shared lease.
            prefix = max(quoted, (item["started_ns"] - begin) * devices)
            deficit = max(deficit, prior + reserved + prefix + remaining - req["limit_ns"])
            remaining -= item["quote_ns"]
            quoted += item["charged_floor_ns"]
            i += 1
        amount = devices * (end - begin)
        actual += amount
        reserved += max(amount, quoted)
        cursor = end
    require(i == len(rows), "unbilled profile attempts")
    return actual, reserved, deficit


def verify(req, events, *, records=None, ledger=None, history=None):
    """Recover even a valid prefix after a hard interruption. Never authorize another run."""
    import switch_rewrite_probe as probe

    pin = probe.check(req)
    return _verified(req, pin, events, records=records, ledger=ledger, history=history)


def _verified(req, pin, events, *, records=None, ledger=None, history=None, register=False):
    """Only for a locally reconstructed request and prefix. No external summary input."""
    import switch_rewrite_probe as probe

    require(
        (req.get("budget_sha256") is not None) == (history is not None),
        "profile requires its budget history",
    )
    require(history is not None or req["plan"]["scope"] == "fixture", "profile history required")
    prior = history.paid if history else 0
    after = history.after if history else 0
    require(prior + req["quoted_ns"] <= req["limit_ns"], "insufficient cumulative profiling budget")
    require(type(events) is list and events, "empty profile journal")
    header = events[0]
    _event(header, "schema request_sha256 clock_sha256" + (" history_sha256" if history else ""))
    require(
        header["kind"] == "header"
        and header["schema"] == SCHEMA
        and header["prior_sha256"] is None
        and header["request_sha256"] == pin,
        "different profile journal",
    )
    schedule = list(probe.sequence(req))
    if history:
        require(
            history.request == pin
            and history.clock == header["clock_sha256"]
            and header["history_sha256"] == history.pin,
            "different profile history or clock",
        )
        seen = history.seen if register else set(history.seen)
    else:
        seen = {pin, digest(req["plan"])}
        for arm in req["plan"]["arms"].values():
            seen.add(digest(arm))
            seen.update(v for k, v in arm.items() if k.endswith("_sha256") and bound_sha(v))
        leases._claim(seen, header["clock_sha256"])
    leases._claim(seen, digest(events))
    rows = []
    paid = cursor = 0
    outstanding = req["quoted_ns"]
    state = "ready"
    reason = None
    for previous, entry in zip(events, events[1:]):
        require(
            state != "closed"
            and type(entry) is dict
            and entry.get("prior_sha256") == digest(previous),
            "profile journal order or prior event drift",
        )
        kind = entry.get("kind")
        if kind == "begin":
            _event(entry, "index started_ns sample_sha256")
            start = entry["started_ns"]
            require(
                state == "ready"
                and leases._number(entry["index"])
                and entry["index"] == len(rows) < len(schedule)
                and leases._number(start)
                and start >= cursor
                and (not after or start > after)
                and prior + paid + outstanding <= req["limit_ns"],
                "unexpected or unaffordable profile start",
            )
            leases._claim(seen, entry["sample_sha256"])
            cell, repeat, name = schedule[len(rows)]
            quoted = cell["card_ns"][name]
            item = dict(
                batch=cell["batch"],
                repeat=repeat,
                arm=name,
                started_ns=start,
                released_ns=None,
                observed_until_ns=start,
                sample_sha256=entry["sample_sha256"],
                activation_sha256=None,
                record_sha256=None,
                charged_floor_ns=quoted,
                quote_ns=quoted,
            )
            rows.append(item)
            cursor = start
            paid += quoted
            outstanding -= quoted
            state = "starting"
        elif kind == "active":
            _event(entry, "activation_sha256")
            require(state == "starting", "unexpected profile activation")
            leases._claim(seen, entry["activation_sha256"])
            item["activation_sha256"] = entry["activation_sha256"]
            state = "active"
        elif kind == "release":
            _event(entry, "released_ns")
            end = entry["released_ns"]
            require(
                state == "active" and leases._number(end) and cursor < end,
                "invalid profile release",
            )
            cards = req["plan"]["arms"][name]["devices"]
            extra = max(0, cards * (end - cursor) - item["charged_floor_ns"])
            item["released_ns"] = end
            item["observed_until_ns"] = end
            item["charged_floor_ns"] += extra
            paid += extra
            cursor = end
            state = "released"
        elif kind == "accept":
            _event(entry, "record_sha256")
            require(state == "released", "profile not released before acceptance")
            leases._claim(seen, entry["record_sha256"])
            item["record_sha256"] = entry["record_sha256"]
            state = "ready"
        elif kind == "done":
            _event(entry, "")
            require(state == "ready" and not outstanding, "incomplete profile")
            reason = "complete"
            state = "closed"
        elif kind == "stop":
            reason = entry.get("reason")
            if reason == "budget":
                _event(entry, "reason")
                require(
                    state == "ready"
                    and outstanding
                    and prior + paid + outstanding > req["limit_ns"],
                    "incorrect profile budget stop",
                )
            else:
                _event(entry, "reason observed_ns")
                require(
                    leases._number(entry["observed_ns"])
                    and cursor <= entry["observed_ns"]
                    and (
                        reason == "activation"
                        and state == "starting"
                        or reason == "unconfirmed_release"
                        and state == "active"
                        or reason in ("capture", "export", "audit")
                        and state == "released"
                    ),
                    "wrong failure phase or observation clock",
                )
                if state in ("starting", "active"):
                    # A stop with no release proof is an open reservation. Do not
                    # present the observation time as the end of the lease.
                    item["observed_until_ns"] = entry["observed_ns"]
                    elapsed = entry["observed_ns"] - item["started_ns"]
                    extra = max(
                        0, req["plan"]["arms"][name]["devices"] * elapsed - item["charged_floor_ns"]
                    )
                    item["charged_floor_ns"] += extra
                    paid += extra
            state = "closed"
        else:
            raise ValueError("unknown profile event")
    if records is not None:
        require(reason == "complete", "stopped journal cannot become a profile")
        _records(rows, records)
    actual = None
    deficit = 0
    target = None
    if ledger is not None:
        leases._claim(seen, digest(ledger))
        actual, paid, deficit = _settle(req, events, rows, ledger, seen, prior, after)
        target = digest([pin, digest(events), digest(ledger)])
        leases._claim(seen, target)
    pending = bool(rows and rows[-1]["released_ns"] is None and ledger is None)
    return dict(
        schema="switch-rewrite-profile-usage/v1",
        probe_sha256=pin,
        journal_sha256=digest(events),
        attempt_sha256=target,
        history_sha256=history.pin if history else None,
        previous_attempts=history.attempts if history else 0,
        previous_charged_ns=prior,
        total_charged_ns=prior + paid,
        total_lease_card_ns=None if actual is None else actual + (history.actual if history else 0),
        prefix_deficit_ns=deficit,
        lease_ledger_sha256=digest(ledger) if ledger is not None else None,
        scope=req["plan"]["scope"],
        status=reason or "interrupted",
        attempts=len(rows),
        accepted=sum(x["record_sha256"] is not None for x in rows),
        missing_release=pending,
        lease_verified=ledger is not None,
        lease_card_ns=actual,
        charged_floor_ns=paid,
        overrun_ns=max(0, prior + paid - req["limit_ns"]),
        remaining_ns=None if ledger is None else max(0, req["limit_ns"] - prior - paid),
        retry_authorized=False,
        performance_evidence=False,
        service_evidence=False,
        task_cost_evidence=False,
        deployment_permitted=False,
    )
