"""Join independently reviewed task journals to already scored joint trials."""

from datetime import date, datetime, timedelta, timezone
import math
import json
import re
import time

import switch_onboarding
from switch_memory import _hashes
from switch_cost import _day, _load
from switch_joint_contract import ARRIVALS, transition_keys
from switch_joint_evidence import identity
from switch_trial import digest, require
import task_cost


def export_inputs(out, entry, policy, result, receipts):
    """Write private task_cost inputs only after normal plan and receipt verification."""
    require(
        entry
        and entry["action"] == "profile_and_tune"
        and not entry["diagnostic_only"]
        and result["scope"] == policy["scope"] == "service"
        and entry["runtime_sha256"] == policy["runtime_sha256"]
        and policy["transition_sha256"]
        == digest([entry["admission_sha256"], entry["baseline_sha256"]])
        and len(result["requests"]) == len(receipts) == len(result["observations"]),
        "need the verified service transition and trial history",
    )
    binding = [entry["selected"], entry.get("integration", {}).get("binding_sha256")]
    require(digest(binding) == policy["implementation_sha256"], "different cost implementation")
    artifacts = {"implementation": binding}
    request = result["decision"].get("request")
    if request:
        require(
            request["step"] == len(receipts) and request["policy_sha256"] == digest(policy),
            "changed cost request",
        )
        artifacts[f"request-{len(receipts)}"] = request
    if receipts:
        received = receipts[-1]
        content = [received[k] for k in ("protocol", "request_sha256", "cells")]
        require(
            received["scope"] == "service"
            and received["request_sha256"] == digest(result["requests"][-1])
            and digest(content) == result["observations"][-1]["content_sha256"],
            "changed cost receipt",
        )
        artifacts[f"evidence-{len(receipts) - 1}"] = content
    require(len(artifacts) > 1, "no trial to account for")
    out.mkdir(exist_ok=False)
    for name, value in artifacts.items():
        with (out / (name + ".json")).open("x", encoding="utf-8") as f:
            f.write(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")))


def _utc(ns):
    return datetime.fromtimestamp(ns // 10**9, timezone.utc).date()


def _claim(seen, key):
    require(key not in seen, "duplicate cost evidence")
    seen.add(key)


def _reservation(data, row, reviewed, seen):
    p, results = row["record"]["protocol"], row["record"]["results"]
    require(
        set(data) == {"lease_sha256", "events"} and identity(data["lease_sha256"]),
        "missing lease proof",
    )
    events = data["events"]
    require(isinstance(events, list) and len(events) >= 4, "incomplete billing events")
    now = time.time_ns()
    for i, event in enumerate(events):
        require(isinstance(event, dict), "invalid billing event")
        fields = {"event", "ns"}
        if i == 0:
            fields.update(("workload", "skill"))
        elif i == len(events) - 1:
            fields.add("evidence")
        elif event.get("event") == "allocate":
            fields.add("cards")
        require(
            set(event) == fields and type(event["ns"]) is int and 0 < event["ns"] <= now,
            "invalid billing events",
        )
    measured = task_cost.measure(events)
    experiment_day = _day(row["date"])
    require(
        measured["workload_sha256"] == p["request_sha256"]
        and measured["skill_sha256"] == p["implementation_sha256"]
        and identity(results.get("content_sha256"))
        and measured["evidence_sha256"] == results["content_sha256"]
        and results["content_sha256"] in set(_hashes(row["record"]))
        and data["lease_sha256"] not in set(_hashes(row["record"]))
        and results["content_sha256"] != results["evidence"]
        and _utc(events[0]["ns"]) <= experiment_day <= _utc(events[-1]["ns"])
        and _utc(events[-1]["ns"]) <= _day(row["available"]) <= reviewed,
        "journal does not match the reviewed plan, implementation, measurement or date",
    )
    _claim(seen, data["lease_sha256"])
    allocations = []
    covers_experiment = False
    for event in events:
        if event["event"] == "allocate":
            start, cards = event["ns"], event["cards"]
        elif event["event"] == "release":
            end = event["ns"]
            require(start < end and cards <= p["hardware"]["devices"], "invalid lease")
            # A task may start early or close late. Only actual allocation
            # intervals [start, end) can attest to an experiment on this day.
            covers_experiment |= _utc(start) <= experiment_day <= _utc(end - 1)
            _claim(seen, (start, end, cards))
            allocations.append((cards, (end - start) / 10**9))
    require(allocations, "no measured reservation")
    require(covers_experiment, "no active allocation on the experiment date")
    # One lease covering the experiment, or individual arm leases in collection order.
    arms = ("control", "treatment")
    cards = {}
    for arm in arms:
        sizes = [p[arm][k] for k in ("tp", "dp", "pp")]
        require(all(type(v) is int and v > 0 for v in sizes), "invalid topology")
        cards[arm] = math.prod(sizes)
    mixed = p["name"] == ARRIVALS
    expected, measured_indices = [], {}
    require(
        type(p["repetitions"]) is int and 3 <= p["repetitions"] <= 10, "invalid repetition count"
    )
    for i in range(1 if mixed else len(p["workloads"])):
        for j in range(p["repetitions"] + 1):
            for arm in arms[::-1] if j % 2 else arms:
                if j and not mixed:
                    measured_indices.setdefault((i, arm), []).append(len(expected))
                span = results["wall"][arm][j - 1]["wall_ms"] / 1000 if mixed and j else 0
                expected.append((cards[arm], span))
    if len(allocations) == 1:
        expected = [(max(cards.values()), sum(span for _, span in expected))]
    require(
        len(allocations) == len(expected)
        and all(
            actual >= needed and elapsed + 1e-9 >= span
            for (actual, elapsed), (needed, span) in zip(allocations, expected)
        ),
        "incomplete reservation for the paired arms",
    )
    if not mixed:
        # A median bounds at least half the measured repetitions in each serial cohort.
        exact = p["output_mode"] == "exact" and not results["hard_failures"]
        needed = math.ceil(p["repetitions"] / 2)
        minimum = 0
        for (i, arm), positions in measured_indices.items():
            cell = results["cells"][i]
            floor = max(
                cell[arm]["ttft_ms"] / 1000,
                (cell["workload"]["output_tokens"] if exact else 2)
                * cell["workload"]["batch"]
                / cell[arm]["throughput_tps"],
            )
            minimum += needed * floor
            if len(allocations) > 1:
                require(
                    sum(allocations[j][1] + 1e-9 >= floor for j in positions) >= needed,
                    "shorter than fixed windows",
                )
        require(sum(t for _, t in allocations) + 1e-9 >= minimum, "shorter than fixed windows")
    return measured["npu_seconds"]


def _hours(data, row, reviewed, seen, by_author, first_allocation):
    """Rebuild the admission and only sum a complete, independently approved task."""
    require(
        set(data)
        == {"task", "catalog", "effort", "manifest_sha256", "integration", "baseline_sha256"},
        "invalid onboarding cost fields",
    )
    p = row["record"]["protocol"]
    catalog, effort = data["catalog"], data["effort"]
    require(isinstance(catalog, dict) and isinstance(effort, dict), "need embedded effort evidence")
    manifest = data["manifest_sha256"]
    work = effort["manifests"].get(manifest)
    integration = data["integration"]
    baseline = data["baseline_sha256"]
    require(
        work
        and digest(work) == manifest
        and work["schema"] == "switch-integration-request/v1"
        and work["case_sha256"] == p["case_sha256"]
        and work["target_sha256"] == p["config_sha256"]
        and work["weight_index_sha256"] == p["weight_index_sha256"]
        and work["baseline_sha256"] == digest(p["control"])
        and (baseline is None or identity(baseline))
        and digest([digest([work, integration]), baseline]) == p["transition_sha256"]
        and digest([work["selected"], integration and integration["binding_sha256"]])
        == p["implementation_sha256"],
        "different onboarding plan or active implementation",
    )
    if integration is None:
        require(all(s["mode"] == "reuse" for s in work["selected"]), "missing integration review")
    else:
        require(
            integration["scope"] == "service"
            and integration["runtime_sha256"] == p["runtime_sha256"]
            and all(
                identity(integration[k])
                for k in ("binding_sha256", "review_sha256", "result_sha256")
            ),
            "different integration runtime or missing review",
        )
    selected = {s["name"] for s in work["selected"]}
    terms = {(s,) for s in selected}
    for a, b, cost in catalog["interactions"]:
        if {a, b} <= selected:
            require(cost is not None, "incompatible onboarding choices")
            terms.add(tuple(sorted((a, b))))
    items = [
        r
        for r in switch_onboarding.reviewed(
            catalog,
            effort,
            before=(reviewed + timedelta(days=1)).isoformat(),
            weight_index_sha256=p["weight_index_sha256"],
        )
        if r["task"] == data["task"]
    ]
    require(
        terms and len(items) == len(terms) and {tuple(sorted(r["terms"])) for r in items} == terms,
        "partial or unreviewed onboarding task",
    )
    _claim(seen, ("task", data["task"]))
    _claim(seen, ("manifest", manifest))
    for r in items:
        require(
            r["manifest_sha256"] == manifest
            and r["target_sha256"] == p["config_sha256"]
            and r["weight_index_sha256"] == p["weight_index_sha256"]
            and _day(r["completed_on"]) <= _day(row["date"])
            and _day(r["reviewed_on"]) <= reviewed <= _day(r["review_by"])
            and (first_allocation is None or r["intervals"][-1]["end_ns"] <= first_allocation),
            "late or mismatched onboarding effort",
        )
        _claim(seen, r["evidence_sha256"])
        intervals = by_author.setdefault(r["author"], [])
        intervals.extend((i["start_ns"], i["end_ns"]) for i in r["intervals"])
    return math.fsum(r["total_hours"] for r in items)


def attach(history, trials, accounting, *, before=None):
    """Add measured costs after predictions. Never consume a value as a prior."""
    bundle = _load(accounting)
    require(
        set(bundle) == {"schema", "entries", "reviews"}
        and bundle.get("schema") == "switch-joint-accounting/v1"
        and isinstance(bundle.get("entries"), list)
        and isinstance(bundle.get("reviews"), dict),
        "invalid accounting bundle",
    )
    today = date.today()
    if before:
        require(_day(before) > date.min, "empty accounting window")
        today = min(today, _day(before) - timedelta(days=1))
    index = {x["id"]: x for x in history}
    costs = {t["id"]: t["cost"] for t in trials}
    seen, keys, by_author = set(), set(), {}
    for entry in bundle["entries"]:
        require(
            set(entry)
            <= {
                "experiment_id",
                "author",
                "record_sha256",
                "transition_sha256",
                "reservation",
                "onboarding",
            },
            "unexpected accounting fields",
        )
        key = entry["experiment_id"]
        _claim(keys, key)
        review = bundle["reviews"].get(key)
        if not review:
            continue
        require(review["sha256"] == digest(entry), "changed accounting record")
        require(
            review["state"] in ("adopted", "pending", "declined", "retired"), "unknown review state"
        )
        if review["state"] != "adopted":
            continue
        require(
            set(review) == {"state", "sha256", "reviewer", "reviewed_on", "review_by"},
            "unexpected accounting review fields",
        )
        reviewed, expiry = _day(review["reviewed_on"]), _day(review["review_by"])
        require(reviewed <= expiry, "invalid review interval")
        if reviewed > today or expiry < today:
            continue
        require(key in index, "unknown or unreviewed joint experiment")
        row = index[key]
        p = row["record"]["protocol"]
        require(
            transition_keys(p)
            and entry["transition_sha256"] == p["transition_sha256"]
            and entry["record_sha256"] == row["sha256"]
            and reviewed >= _day(row["available"])
            and all(
                isinstance(v, str) and re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,95}", v)
                for v in (entry["author"], review["reviewer"])
            )
            and entry["author"] != review["reviewer"]
            and ("reservation" in entry or "onboarding" in entry),
            "need independent cost review for this experiment and implementation",
        )
        first_allocation = None
        if "reservation" in entry:
            costs[key]["total_card_seconds"] = _reservation(
                entry["reservation"], row, reviewed, seen
            )
            first_allocation = next(
                r["ns"] for r in entry["reservation"]["events"] if r["event"] == "allocate"
            )
        if "onboarding" in entry:
            costs[key]["onboarding_hours"] = _hours(
                entry["onboarding"], row, reviewed, seen, by_author, first_allocation
            )
        costs[key]["reviewed_on"] = review["reviewed_on"]
        costs[key]["accounting_sha256"] = review["sha256"]
        costs[key]["review_sha256"] = digest(review)
    require(set(bundle["reviews"]) <= keys, "orphan accounting review")
    for stamps in by_author.values():
        stamps.sort()
        require(all(a[1] <= b[0] for a, b in zip(stamps, stamps[1:])), "overlapping human work")
    return dict(
        reservations=sum(c["total_card_seconds"] is not None for c in costs.values()),
        onboarding_tasks=sum(c["onboarding_hours"] is not None for c in costs.values()),
        scope="Measured allocations and complete human tasks only. Window costs are a subset.",
    )
