"""Join measured host events and every aligned device segment for each fixed group."""

from collections import Counter

import switch_chain_bounds as paths
import switch_rewrite_host as host
from switch_trial import digest, require

SCHEMA = "switch-rewrite-dependencies/v1"
HOST = ("queue", "launch", "schedule", "compile", "sync", "capacity")
KINDS = (*HOST, "compute", "communication", "memory", "unknown")
FIELDS = ("min_ns", "max_ns", "lower_ns", "upper_ns", "removable_ns", "removable_lower_ns")


def bind(export, groups, *, synthetic):
    """Seal the declared correlations to a particular activation, clocks and CSV manifests."""
    return dict(
        schema=SCHEMA,
        clock="perf_counter_ns",
        synthetic=synthetic,
        sample_sha256=export["sample_sha256"],
        activation_sha256=export["activation_sha256"],
        files_sha256=digest(export["files"]),
        clocks_sha256=digest(export["clocks"]),
        groups=groups,
    )


def records(export, size, synthetic):
    doc = export["dependencies"]
    require(type(doc) is dict and type(doc.get("groups")) is list, "missing dependency trace")
    groups = doc["groups"]
    require(
        len(groups) == size and digest(doc) == digest(bind(export, groups, synthetic=synthetic)),
        "different dependencies, clocks, files or activation",
    )
    return groups


def analyze(group, devices, record, error_ns, *, waits=()):
    """Run on a single group, with times and source labels supplied by the CSV verifier."""
    rows = host.build(group, devices, record)
    blocked = {w["host_id"] for w in waits}
    for row in rows:
        if row["id"] in blocked:
            require(row["kind"] == "sync", "allocation must bind an observed sync")
            row["kind"] = "capacity"
    span = max(r["end_ns"] for r in group["requests"]) - group["start_ns"]
    # Only profile device-compute labels. A runtime name is not proof of a call site.
    durations = Counter()
    for e in rows:
        if e["kind"] == "compute":
            durations[e["label"]] += e["end_ns"] - e["start_ns"]
        else:
            e.pop("label", None)
    labels = sorted(durations, key=lambda k: (-durations[k], k))
    result = paths.analyze(rows, span, error_ns=error_ns, labels=labels[:32])
    result.update(
        span_ns=span,
        labels_complete=len(labels) <= 32,
        counts=dict(Counter(e["kind"] for e in rows)),
    )
    return result


def _sum(rows, key, labels):
    return {
        label: {
            field: sum(row[key][label][field] for row in rows if label in row[key])
            for field in FIELDS
        }
        for label in labels
    }


def aggregate(samples):
    """Independent groups run sequentially. Sum bounds, never concatenate their clock gaps."""
    rows = [s["chain"] for s in samples]
    totals = _sum(rows, "by_kind", KINDS)
    span = sum(r["span_ns"] for r in rows)
    critical = sum(r["critical_ns"] for r in rows)
    error = sum(r["error_ns"] for r in rows)
    slack = span - critical
    counts = Counter()
    for r in rows:
        counts.update(r["counts"])
    labels_complete = all(r["labels_complete"] for r in rows)
    # When a label has incomplete coverage, even the observed maximum can be misleading.
    names = sorted({k for r in rows for k in r["by_label"]}) if labels_complete else []
    by_label = _sum(rows, "by_label", names)
    top = max(totals, key=lambda k: totals[k]["lower_ns"])
    competitor = max(v["upper_ns"] for k, v in totals.items() if k != top)
    # Give all unexplained time to the strongest competitor, including clock slack.
    if counts["unknown"] or totals[top]["lower_ns"] <= competitor + slack + error:
        top = "unknown"
    return dict(
        dominant=top,
        groups=len(rows),
        span_ns=span,
        error_ns=error,
        critical_ns=critical,
        unattributed_ns=slack,
        by_kind=totals,
        by_label=by_label,
        labels_complete=labels_complete,
        counts=dict(counts),
        scope="declared_dependencies_only",
        automatic_patch=False,
        speedup_proven=False,
    )


def compare(first, second):
    """Only assert a direction when the full uncertainty intervals are disjoint."""
    delta = {}
    for kind in KINDS:
        a, b = first["by_kind"][kind], second["by_kind"][kind]
        low, high = b["lower_ns"] - a["upper_ns"], b["upper_ns"] - a["lower_ns"]
        delta[kind] = dict(
            lower_ns=low,
            upper_ns=high,
            direction="increased" if low > 0 else "decreased" if high < 0 else "unresolved",
        )
    return dict(
        by_kind=delta,
        critical_delta_ns=second["critical_ns"] - first["critical_ns"],
        slack_delta_ns=second["unattributed_ns"] - first["unattributed_ns"],
        error_ns=first["error_ns"] + second["error_ns"],
        speedup_proven=False,
    )


def features(row):
    c = row["chain"]
    return {k: v["lower_ns"] / c["span_ns"] for k, v in c["by_kind"].items()}
