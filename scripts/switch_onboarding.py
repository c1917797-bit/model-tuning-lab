"""Turn task_cost journals and explicit active human intervals into pending effort."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time

from switch_arch import _digest
import switch_cost as cost
from switch_trial import digest, require
import task_cost

HOUR_NS = 3600 * 10**9
HISTORY_KEYS = {
    "original_catalog_sha256",
    "implementation_effort_sha256",
    "implementation_effort_before",
    "implementation_effort_ids",
}


def _sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) and value != "0" * 64


def _actual(obj):
    return isinstance(obj, dict) and all(
        obj.get(k, False) is False for k in ("synthetic", "demo", "fixture", "estimated")
    )


def _manifest(catalog, work, checkpoint):
    require(
        _actual(work)
        and _actual(catalog)
        and work.get("schema") == "switch-integration-request/v1"
        and type(work.get("layers")) is int
        and work["layers"] > 0
        and isinstance(work.get("removed"), list)
        and type(work.get("resumable")) is bool
        and work.get("source_sha256") == catalog["source_sha256"]
        and work.get("target_sha256") == catalog["target_sha256"]
        and work.get("weight_index_sha256") == checkpoint
        and all(
            _sha(work.get(k))
            for k in (
                "source_sha256",
                "target_sha256",
                "case_sha256",
                "baseline_sha256",
                "catalog_sha256",
                "weight_index_sha256",
            )
        ),
        "invalid transition or checkpoint",
    )
    original = _digest(catalog)
    if HISTORY_KEYS.intersection(work):
        require(
            HISTORY_KEYS <= work.keys()
            and work.get("original_catalog_sha256") == original
            and _sha(work.get("implementation_effort_sha256")),
            "invalid calibrated transition origin",
        )
    else:
        require(work["catalog_sha256"] == original, "wrong transition catalog")
    chosen = set()
    require(isinstance(work.get("selected"), list) and work["selected"], "empty transition")
    for item in work["selected"]:
        name = item["name"]
        option = catalog["options"].get(name)
        require(
            option
            and _actual(item)
            and _actual(option)
            and name not in chosen
            and item["mode"] == option["mode"]
            and item["covers"] == option["covers"],
            "wrong implementation in transition",
        )
        chosen.add(name)
    return chosen


def _document(text, expected, fields):
    require(
        isinstance(text, str) and hashlib.sha256(text.encode()).hexdigest() == expected,
        "task journal artifact digest mismatch",
    )
    obj = json.loads(text.removeprefix("\ufeff"), object_pairs_hook=cost._unique)
    require(isinstance(obj, dict) and set(obj) == set(fields.split()), "invalid task artifact")
    return obj


def _observation(catalog, record, manifests, checkpoint):
    require(
        isinstance(record, dict) and set(record) == {"events", "work_text", "evidence_text"},
        "missing onboarding journal",
    )
    events = record["events"]
    require(isinstance(events, list) and len(events) >= 2, "missing journal boundaries")
    now = time.time_ns()
    for i, event in enumerate(events):
        require(isinstance(event, dict), "invalid journal event")
        expected = {"event", "ns"}
        if i == 0:
            expected.update(("workload", "skill"))
        elif i == len(events) - 1:
            expected.add("evidence")
        elif event.get("event") == "allocate":
            expected.add("cards")
        require(
            set(event) == expected and type(event["ns"]) is int and 0 < event["ns"] <= now,
            "invalid journal event or time",
        )
    measured = task_cost.measure(events)
    require(
        _sha(measured["skill_sha256"])
        and measured["skill_sha256"]
        not in (measured["workload_sha256"], measured["evidence_sha256"]),
        "missing or reused skill digest",
    )
    job = _document(
        record["work_text"],
        measured["workload_sha256"],
        "schema id task author terms basis manifest_sha256",
    )
    evidence = _document(
        record["evidence_text"],
        measured["evidence_sha256"],
        "schema kind workload_sha256 intervals",
    )
    key = job["manifest_sha256"]
    require(
        job["schema"] == "switch-onboarding-work/v1"
        and key in manifests
        and key == digest(manifests[key]),
        "unbound transition request",
    )
    manifest = manifests[key]
    selected = _manifest(catalog, manifest, checkpoint)
    intervals = evidence["intervals"]
    require(
        evidence["schema"] == "switch-active-effort/v1"
        and evidence["kind"] == "actual_human_work"
        and evidence["workload_sha256"] == measured["workload_sha256"]
        and isinstance(intervals, list)
        and intervals,
        "need actual human work",
    )
    ns = dict.fromkeys(cost.PHASES, 0)
    # elapsed_s and npu_seconds include machine time or idle time. Neither is human effort.
    previous = events[0]["ns"]
    for span in intervals:
        require(
            isinstance(span, dict)
            and set(span) == {"phase", "start_ns", "end_ns"}
            and span["phase"] in ns,
            "invalid work phase",
        )
        start, end = span["start_ns"], span["end_ns"]
        require(
            type(start) is int and type(end) is int and previous <= start < end <= events[-1]["ns"],
            "overlap or out-of-journal human interval",
        )
        ns[span["phase"]] += end - start
        previous = end
    day = datetime.fromtimestamp(events[-1]["ns"] // 10**9, timezone.utc).date().isoformat()
    row = dict(
        id=job["id"],
        task=job["task"],
        author=job["author"],
        terms=job["terms"],
        basis=job["basis"],
        catalog_sha256=digest(catalog),
        evidence_sha256=digest(record),
        completed_on=day,
        hours={k: v / HOUR_NS for k, v in ns.items()},
        total_hours=sum(ns.values()) / HOUR_NS,
    )
    cost._observation(row, cost._costs(catalog), digest(catalog))
    require(set(row["terms"]) <= selected, "effort outside selected implementations")
    detail = dict(
        row,
        manifest_sha256=key,
        target_sha256=manifest["target_sha256"],
        weight_index_sha256=checkpoint,
        workload_sha256=measured["workload_sha256"],
        skill_sha256=measured["skill_sha256"],
        intervals=intervals,
    )
    return row, detail


def _price(catalog, data, before):
    report = cost.calibrate(catalog, data, before=before)
    ids = []
    for change in report["changes"]:
        for source in change["sources"]:
            name = source["id"]
            ids.append(name)
            source["decision_sha256"] = digest(data["reviews"][name])
    report["applied_ids"] = ids
    report["applied_sha256"] = digest([report["before"], report["changes"]])
    return report


def _history(catalog, work, data, journals, started_ns):
    """Rebuild the exact earlier prices without admitting later decisions or self-ancestry."""
    ids = work["implementation_effort_ids"]
    require(
        isinstance(ids, list)
        and ids
        and all(isinstance(name, str) and name in journals for name in ids)
        and len(set(ids)) == len(ids),
        "missing or repeated pricing source",
    )
    started_on = datetime.fromtimestamp(started_ns // 10**9, timezone.utc).date()
    for name in ids:
        review = data["reviews"].get(name)
        require(
            journals[name]["events"][-1]["ns"] <= started_ns
            and review
            and cost._day(review.get("reviewed_on")) <= started_on,
            "late or cyclic pricing source",
        )
    subset = dict(
        data,
        before=work["implementation_effort_before"],
        observations=[row for row in data["observations"] if row["id"] in ids],
        reviews={name: data["reviews"][name] for name in ids},
    )
    prior = _price(catalog, subset, None)
    require(
        prior["applied_ids"] == ids
        and prior["applied_sha256"] == work["implementation_effort_sha256"]
        and _digest(prior["catalog"]) == work["catalog_sha256"],
        "changed earlier prices",
    )


def _check(catalog, effort, before, checkpoint):
    data = cost._load(effort)
    require(
        isinstance(data, dict)
        and isinstance(data.get("journals"), dict)
        and isinstance(data.get("manifests"), dict)
        and data["manifests"]
        and isinstance(data.get("observations"), list)
        and isinstance(data.get("reviews"), dict),
        "model effort requires journals and manifests",
    )
    require(all(_actual(review) for review in data["reviews"].values()), "invalid effort review")
    bundle_sha = digest(data)
    manifests = data.pop("manifests")
    journals = data.pop("journals")
    if checkpoint is None:
        checkpoint = next(iter(manifests.values()))["weight_index_sha256"]
    details = {}
    starts = {}
    authors = defaultdict(set)
    tasks = {}
    by_author = defaultdict(list)
    for claimed in data["observations"]:
        name = claimed["id"]
        row, detail = _observation(catalog, journals.get(name), manifests, checkpoint)
        require(digest(row) == digest(claimed), "claimed effort differs from journal")
        key = detail["manifest_sha256"]
        require(tasks.setdefault(row["task"], key) == key, "task spans different work orders")
        start = journals[name]["events"][0]["ns"]
        starts[key] = min(starts.get(key, start), start)
        details[name] = detail
        authors[row["task"]].add(row["author"])
        by_author[row["author"]].extend((s["start_ns"], s["end_ns"]) for s in detail["intervals"])
    require(
        set(journals) == set(details) and set(manifests) == set(starts),
        "orphan onboarding evidence",
    )
    for spans in by_author.values():
        spans.sort()
        require(
            all(a[1] <= b[0] for a, b in zip(spans, spans[1:])),
            "overlapping human time across tasks",
        )
    report = _price(catalog, data, before)
    for key, work in manifests.items():
        if "implementation_effort_ids" in work:
            _history(catalog, work, data, journals, starts[key])
    report["effort_sha256"] = bundle_sha
    accepted = []
    for change in report["changes"]:
        for source in change["sources"]:
            name = source["id"]
            review = data["reviews"][name]
            detail = details[name]
            require(
                review["reviewer"] not in authors[detail["task"]], "task co-author reviewed effort"
            )
            accepted.append(
                dict(detail, **{k: review[k] for k in ("reviewer", "reviewed_on", "review_by")})
            )
    return report, accepted


def calibrate(catalog, effort, *, before=None, weight_index_sha256=None):
    """Apply the shared model of human cost only after validating original evidence."""
    return _check(cost._load(catalog), effort, before, weight_index_sha256)[0]


def reviewed(catalog, effort, *, before=None, weight_index_sha256=None):
    """Accounting rows include actual intervals and independent review, never the prior."""
    return _check(cost._load(catalog), effort, before, weight_index_sha256)[1]


def propose(catalog, work, records, *, before, existing=None):
    """Append pending rows without modifying the input bundle or approving a review."""
    catalog = cost._load(catalog)
    work = cost._load(work)
    if existing is None:
        data = dict(
            schema="switch-effort/v1",
            catalog_sha256=digest(catalog),
            observations=[],
            reviews={},
            journals={},
            manifests={},
        )
    else:
        data = cost._load(existing)
        calibrate(catalog, data, weight_index_sha256=work["weight_index_sha256"])
    data["before"] = before
    data["manifests"][digest(work)] = work
    require(isinstance(records, list) and records, "missing journals")
    for record in records:
        raw = cost._load(record)
        row, detail = _observation(catalog, raw, data["manifests"], work["weight_index_sha256"])
        require(detail["manifest_sha256"] == digest(work), "journal belongs to a different request")
        name = row["id"]
        require(name not in data["journals"], "duplicate journal id")
        data["observations"].append(row)
        data["reviews"][name] = dict(state="pending", sha256=digest(row))
        data["journals"][name] = raw
    calibrate(catalog, data, weight_index_sha256=work["weight_index_sha256"])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("work", type=Path)
    for field in ("journal", "workload", "evidence", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--existing", type=Path)
    parser.add_argument("--before", required=True)
    args = parser.parse_args()
    record = dict(
        work_text=args.workload.read_text(encoding="utf8"),
        evidence_text=args.evidence.read_text(encoding="utf8"),
        events=[
            json.loads(line, object_pairs_hook=cost._unique)
            for line in args.journal.read_bytes().splitlines()
        ],
    )
    data = propose(args.catalog, args.work, [record], before=args.before, existing=args.existing)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
