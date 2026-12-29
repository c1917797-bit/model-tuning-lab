"""Reconcile a closed calendar journal with the independently checked task register."""

import time

import switch_rewrite_clock as clock
import task_cost
from switch_trial import digest, require
from switch_tuning import bound_sha


SCHEMA = "switch-task-timeline/v1"
_COUNTERS = {"repeat_runs", "interventions", "failure_recurrences", "baseline_reused"}
_PURPOSES = {"diagnostic", "screen", "screen_failure", "benchmark", "failure"}


def _clock(manifest, events, mapping, pin):
    require(
        type(mapping) is dict
        and bound_sha(pin)
        and digest(mapping) == pin
        and set(mapping)
        == {
            "schema",
            "manifest_sha256",
            "events_sha256",
            "clock_sha256",
            "skill_sha256",
            "calibration_sha256",
            "max_drift_ppm",
            "anchors",
        }
        and mapping["schema"] == SCHEMA
        and mapping["manifest_sha256"] == digest(manifest)
        and mapping["events_sha256"] == digest(events)
        and mapping["clock_sha256"] == manifest["clock_sha256"]
        and bound_sha(mapping["skill_sha256"])
        and bound_sha(mapping["calibration_sha256"]),
        "unbound task timeline",
    )
    anchors = mapping["anchors"]
    require(type(anchors) is list, "missing task clock anchors")
    points = []
    for row in anchors:
        require(
            type(row) is dict and set(row) == {"task_ns", "calendar_ns", "error_ns"},
            "invalid task clock anchor",
        )
        points.append(
            dict(device_ns=row["task_ns"], host_ns=row["calendar_ns"], error_ns=row["error_ns"])
        )
    model = clock._Clock(
        dict(schema=clock.SCHEMA, max_drift_ppm=mapping["max_drift_ppm"], anchors=points)
    )
    require(points[-1]["host_ns"] <= time.time_ns(), "future calendar anchor")
    return model


def _journal(manifest, events, mapping):
    require(type(events) is list and len(events) >= 2, "need a closed task journal")
    now = time.time_ns()
    boundaries = []
    for index, event in enumerate(events):
        require(type(event) is dict and type(event.get("event")) is str, "invalid calendar event")
        kind = event["event"]
        fields = {"event", "ns"}
        if index == 0:
            require(kind == "start", "missing task start")
            fields.update(("workload", "skill"))
        elif index == len(events) - 1:
            require(kind in ("first-pass", "not-first-pass"), "missing task end")
            fields.add("evidence")
        elif kind == "allocate":
            fields.add("cards")
            boundaries.append(event)
        elif kind == "release":
            boundaries.append(event)
        else:
            require(kind in _COUNTERS, "unknown or misplaced task event")
        require(
            set(event) == fields and clock._ns(event["ns"]) and 0 < event["ns"] <= now,
            "invalid calendar fields or timestamp",
        )
    measured = task_cost.measure(events)
    require(
        events[0]["ns"] < events[-1]["ns"]
        and measured["workload_sha256"] == manifest["plan_sha256"]
        and measured["skill_sha256"] == mapping["skill_sha256"]
        and measured["evidence_sha256"] == mapping["manifest_sha256"],
        "wrong task start or closing evidence",
    )
    return measured, boundaries


def verify(manifest, events, mapping, mapping_sha256):
    """Consistency check only. The caller must independently verify the full manifest."""
    require(
        type(manifest) is dict
        and manifest.get("schema") == "switch-rewrite-task/v1"
        and type(manifest.get("leases")) is list
        and all(bound_sha(manifest.get(k)) for k in ("plan_sha256", "clock_sha256")),
        "invalid task manifest",
    )
    model = _clock(manifest, events, mapping, mapping_sha256)
    measured, boundaries = _journal(manifest, events, mapping)
    leases = manifest["leases"]
    require(len(boundaries) == 2 * len(leases), "different lease count")
    unit = clock._M
    require(
        model.bounds(model.x[0])[1] <= events[0]["ns"] * unit
        and model.bounds(model.x[-1])[0] >= events[-1]["ns"] * unit,
        "anchors must cover the whole task journal",
    )
    actual = calendar = max_error = 0
    previous = None
    calibration = mapping["calibration_sha256"]
    require(
        all(calibration != v for k, v in mapping.items() if k != "calibration_sha256")
        and all(calibration != v for v in manifest.values()),
        "need independent calibration evidence",
    )
    seen = {calibration}
    for i, lease in enumerate(leases):
        require(
            type(lease) is dict
            and set(lease)
            == {"purpose", "lease_sha256", "release_sha256", "start_ns", "end_ns", "devices"}
            and type(lease["purpose"]) is str
            and lease["purpose"] in _PURPOSES
            and all(clock._ns(lease[k]) for k in ("start_ns", "end_ns", "devices"))
            and lease["start_ns"] < lease["end_ns"]
            and lease["devices"] > 0,
            "invalid task lease",
        )
        for field in ("lease_sha256", "release_sha256"):
            proof = lease[field]
            require(bound_sha(proof) and proof not in seen, "missing or reused task lease proof")
            seen.add(proof)
        start, end = boundaries[2 * i : 2 * i + 2]
        cards = lease["devices"]
        require(
            start["cards"] == cards and start["ns"] < end["ns"], "different cards or empty lease"
        )
        for x, y in ((lease["start_ns"], start["ns"]), (lease["end_ns"], end["ns"])):
            require(model.x[0] <= x <= model.x[-1], "lease outside task clock anchors")
            low, high = model.bounds(x)
            require(low <= y * unit <= high, "calendar endpoint outside calibrated envelope")
            max_error = max(max_error, y * unit - low, high - y * unit)
            if previous is not None:
                # Pointwise envelopes alone could choose a different clock offset
                # at each endpoint. Check durations AND gaps on the same clock.
                dx, dy = x - previous[0], y - previous[1]
                require(
                    dx >= 0 and abs(dy - dx) * unit <= model.rate * dx,
                    "overlap or impossible duration or gap under calibrated drift",
                )
            previous = (x, y)
        actual += (lease["end_ns"] - lease["start_ns"]) * cards
        calendar += (end["ns"] - start["ns"]) * cards
    return dict(
        schema="switch-task-timeline-report/v1",
        mapping_sha256=mapping_sha256,
        **{
            k: mapping[k]
            for k in ("manifest_sha256", "events_sha256", "clock_sha256", "calibration_sha256")
        },
        **{
            k: measured[k]
            for k in (
                "workload_sha256",
                "skill_sha256",
                "evidence_sha256",
                "first_pass",
                *sorted(_COUNTERS),
            )
        },
        max_drift_ppm=model.rate,
        max_endpoint_error_ns=(max_error + unit - 1) // unit,
        lease_count=len(leases),
        actual_ns=actual,
        calendar_card_ns=calendar,
        elapsed_ns=events[-1]["ns"] - events[0]["ns"],
        additional_charge_ns=0,
        onboarding_hours=None,
    )
