"""Reconcile a correlated event DAG with one switch_profile capture, offline."""

import hashlib
import json
from pathlib import Path
import sys
from collections import Counter, defaultdict

import switch_chain_bounds
import switch_rewrite_allocation as allocation
from switch_graph import check_silu_mul_site
from switch_phase_pair import signature
from switch_trial import digest, require

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples/switch_attribution/compute.json"
ANALYSIS = ROOT / "projects/qwen38-stable30-20261221/analysis"
sys.path.insert(0, str(ANALYSIS))
try:
    import flow_rank30 as flow
finally:
    sys.path.pop(0)

DEVICE = {"compute": "compute_union_us", "communication": "comm_union_us", "memory": "dma_union_us"}
KINDS = ("queue", "launch", "compile", "capacity", *DEVICE)


def fixture(profile):
    """Bind the example to the checked-in capture, allowing native checkout EOLs."""
    from switch_profile import analyze

    expected = analyze(ROOT / "examples/switch_profile/compute", expected_ranks=4)
    require(profile == expected and profile["synthetic"], "fixture requires the compute capture")
    doc = json.loads(DEMO.read_bytes())
    doc["profile_sha256"] = profile["evidence_sha256"]
    return doc


def _critical(rows, remove=None):
    """Longest dependency-connected work chain. Never fill gaps between events."""
    best = {}
    parent = {}
    for event in rows:
        key = event["id"]
        pred = max(event["deps"], key=best.get, default=None)
        parent[key] = pred
        duration = event["end_ns"] - event["start_ns"]
        best[key] = best.get(pred, 0) + (0 if event["kind"] == remove else duration)
    key = max(best, key=best.get)
    chain = set()
    while key is not None:
        chain.add(key)
        key = parent[key]
    return max(best.values()), chain


def _phase_evidence(profile, tasks, rows, span):
    """Reconcile the complete two-shape operator before attributing any critical time."""
    label = "rms_norm_gated"
    if label not in tasks or not isinstance(signature(profile, tasks[label])[0], dict):
        return {}
    events = [e for e in rows if e["kind"] == "compute" and e["label"] == label]
    if not events:
        return {}
    n = profile["expected_ranks"]
    timing = profile.get("phase_timing", {}).get(label)
    require(timing and timing["span_ns"] == span, "unbound phase window or rank clocks")
    summary = {
        p: dict(task_segments=[0] * n, task_ns=[0] * n, critical_ns=0)
        for p in ("prefill", "decode")
    }
    intervals = []
    for event in events:
        phase = event.get("phase")
        require(phase in ("prefill", "decode"), "missing or unknown phase")
        rank, start, end = event["rank"], event["start_ns"], event["end_ns"]
        intervals.append((rank, phase, start, end))
        item = summary[phase]
        item["task_segments"][rank] += 1
        item["task_ns"][rank] += end - start
    require(digest(sorted(intervals)) == timing["events_sha256"], "changed phase task intervals")
    phased = [
        dict(e, label=e["phase"] if e["kind"] == "compute" and e["label"] == label else None)
        for e in rows
    ]
    bounds = switch_chain_bounds.analyze(phased, span, labels=list(summary))["by_label"]
    for phase, item in summary.items():
        item["critical_ns"] = bounds[phase]["min_ns"]
        item["critical_max_ns"] = bounds[phase]["max_ns"]
        hot = next(h for h in profile["phases"][phase]["hotspots"] if h["label"] == label)
        require(
            item["task_segments"] == hot["task_segments"]
            and [ns / 1000 for ns in item["task_ns"]] == hot["task_sum_us"],
            "inconsistent phase task totals",
        )
    return {label: summary}


def _bind_source_window(profile, source, rows, span):
    """A phase-free single-shape declaration still owes every interval on every rank."""
    label = source["label"]
    timing = profile.get("phase_timing", {}).get(label)
    require(timing and timing["span_ns"] == span, "unbound source phase window or rank clocks")
    events = [e for e in rows if e["kind"] == "compute" and e["label"] == label]
    if any("phase" in e for e in events):
        require(
            all(e.get("phase") in profile["included_phases"] for e in events),
            "partial or unknown source phases",
        )
        intervals = [(e["rank"], e["phase"], e["start_ns"], e["end_ns"]) for e in events]
        expected = timing["events_sha256"]
    else:
        intervals = [(e["rank"], e["start_ns"], e["end_ns"]) for e in events]
        expected = timing.get("intervals_sha256")
    require(digest(sorted(intervals)) == expected, "changed source phase task intervals")


def _sources(sources, tasks, calls, critical, span, model_path=None, profile=None):
    result, known = [], set()
    for source in sources:
        label = source["label"]
        require(label in tasks and calls[label] and label not in known, "unobserved source")
        known.add(label)
        hot = tasks[label]
        shape, dtype = signature(profile or {}, hot)
        require(
            shape
            and digest(source["shape"]) == digest(shape)
            and dtype
            and source["dtype"] == dtype,
            "signature mismatch",
        )
        if isinstance(shape, dict):
            require(calls[label] == sum(hot["task_segments"]), "missing phase task events")
        name, line = source["path"], source["line"]
        if name == "@model":
            require(model_path is not None, "need explicit model source")
            path = Path(model_path).resolve()
        else:
            path = (ROOT / name).resolve()
        require(
            not Path(name).is_absolute()
            and ".." not in Path(name).parts
            and (name == "@model" or path.is_relative_to(ROOT))
            and path.suffix in (".py", ".cpp", ".cc", ".cu")
            and path.is_file()
            and path.stat().st_size <= 4 * 1024**2,
            "invalid source file",
        )
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        text = raw.decode("utf-8-sig")
        lines = text.splitlines()
        require(
            hashlib.sha256(raw).hexdigest() == source["sha256"]
            and type(line) is int
            and 1 <= line <= len(lines)
            and lines[line - 1].strip(),
            "source drift or invalid line",
        )
        if label == "silu_mul":
            require(path.suffix == ".py", "silu_mul requires a Python call site")
            check_silu_mul_site(text, line)
        elif label == "rms_norm_gated":
            from switch_graph import check_rms_norm_gated_site

            require(path.suffix == ".py", "rms_norm_gated requires a Python call site")
            check_rms_norm_gated_site(text, line)
        result.append(
            dict(
                label=label,
                path="@model" if name == "@model" else path.relative_to(ROOT).as_posix(),
                line=line,
                sha256=source["sha256"],
                shape=shape,
                dtype=dtype,
                calls=calls[label],
                critical_fraction=critical[label] / span,
            )
        )
    return result


def attribute(profile: dict, path: Path, *, model_path=None) -> dict:
    """Read an explicit event sidecar. Host time is never inferred from an NPU gap."""
    doc = (
        fixture(profile)
        if Path(path).resolve() == DEMO
        else json.loads(Path(path).read_text(encoding="utf-8-sig"))
    )
    require(
        doc["schema"] == "switch-events/v1"
        and doc["clock"] == "correlated_ns"
        and doc["synthetic"] is profile["synthetic"]
        and doc["profile_sha256"] == profile["evidence_sha256"],
        "wrong capture or clock",
    )
    ranks = profile["observed_ranks"]
    require(
        ranks == profile["expected_ranks"] == len(profile["ranks"])
        and "incomplete_task_timing" not in profile["warnings"],
        "incomplete profile",
    )
    span = doc["span_ns"]
    require(type(span) is int and 0 < span < 2**63, "invalid window")
    events = doc["events"]
    require(isinstance(events, list) and 1 <= len(events) <= 100000, "missing or excessive events")
    ids = {e["id"]: e for e in events}
    require(len(ids) == len(events) and all(type(k) is str and k for k in ids), "duplicate event")
    tasks = {}
    for hot in profile["hotspots"]:
        require(hot["label"] not in tasks, "ambiguous hotspot signature")
        tasks[hot["label"]] = hot
    peak = doc.get("memory")
    memory = None
    if peak:
        p, cap = peak["peak_bytes"], peak["capacity_bytes"]
        require(
            type(cap) is int
            and cap > 0
            and len(p) == ranks
            and all(type(x) is int and 0 <= x <= cap for x in p),
            "invalid memory samples",
        )
        memory = dict(
            peak_bytes=p,
            capacity_bytes=cap,
            peak_fraction=max(p) / cap,
            min_headroom_bytes=cap - max(p),
        )
    spans = defaultdict(list)
    collectives = defaultdict(dict)
    durations, calls, counts = Counter(), Counter(), Counter()
    waits = []
    for e in events:
        kind, lo, hi, deps = e["kind"], e["start_ns"], e["end_ns"], e["deps"]
        require(
            kind in KINDS and type(lo) is type(hi) is int and 0 <= lo < hi <= span,
            "invalid event or time range",
        )
        require(
            isinstance(deps, list)
            and len(deps) == len(set(deps))
            and all(d in ids and ids[d]["end_ns"] <= lo for d in deps),
            "missing, cyclic or overlapping dependency",
        )
        if kind in DEVICE or kind == "capacity":
            rank = e["rank"]
            require(type(rank) is int and 0 <= rank < ranks, "unknown rank")
        if kind == "capacity":
            require(
                memory and type(e["requested_bytes"]) is int and "allocation" in e,
                "no live capacity stall evidence",
            )
            w = e["allocation"]
            allocation.verify_wait(w, e, p, cap)
            waits.append(w)
        if kind not in DEVICE:
            continue
        label = e["label"]
        require(label in tasks and tasks[label]["family"] == kind, "profile label mismatch")
        hot = tasks[label]
        calls[label] += 1
        counts[label, rank] += 1
        require(counts[label, rank] <= hot["task_segments"][rank], "too many task events")
        durations[label, rank] += hi - lo
        require(
            durations[label, rank] <= round(hot["task_sum_us"][rank] * 1000),
            "event exceeds captured task time",
        )
        spans[kind, rank].append((lo, hi))
        if kind == "communication":
            group = collectives[e["collective"]]
            require(rank not in group, "duplicate collective rank")
            group[rank] = (label, hi - lo)
    for w in waits:
        target = ids.get(w["consumer_id"])
        require(
            target
            and target["kind"] in DEVICE
            and target["rank"] == w["rank"]
            and target["start_ns"] >= w["retry_ns"]
            and allocation._depends(ids, w["consumer_id"], w["host_id"]),
            "missing same-rank capacity consumer",
        )
    if waits:
        allocation.verify_transactions(
            waits, {w["consumer_id"]: ids[w["consumer_id"]]["start_ns"] for w in waits}
        )
    for (kind, rank), pieces in spans.items():
        (covered,) = flow.coverage(pieces, [0, span])
        require(
            covered <= round(profile["ranks"][rank][DEVICE[kind]] * 1000),
            "event union exceeds capture",
        )
    spreads, slowest = [], Counter()
    for group in collectives.values():
        require(
            len(group) == ranks and len({label for label, _ in group.values()}) == 1,
            "incomplete or inconsistent collective",
        )
        values = [group[r][1] for r in range(ranks)]
        spreads.append(flow.spread(values))
        if values.count(max(values)) == 1:
            slowest[values.index(max(values))] += 1
    rows = sorted(events, key=lambda e: (e["end_ns"], e["id"]))
    paired = _phase_evidence(profile, tasks, rows, span)
    labels = [r["label"] for r in doc.get("sources", [])]
    # Do not let a host annotation impersonate an operator or break a tie by event ID.
    scoped = [e if e["kind"] in DEVICE else dict(e, label=None) for e in rows]
    bounds = switch_chain_bounds.analyze(scoped, span, labels=labels)
    length = bounds["critical_ns"]
    top = bounds["dominant"]
    weights = bounds["by_kind"]
    features = {kind: weights.get(kind, {}).get("min_ns", 0) / span for kind in KINDS}
    saved = weights.get(top, {}).get("removable_ns", 0)
    critical = {k: b["min_ns"] for k, b in bounds["by_label"].items()}
    sources = _sources(doc.get("sources", []), tasks, calls, critical, span, model_path, profile)
    for source in sources:
        if not isinstance(source["shape"], dict):
            _bind_source_window(profile, source, rows, span)
        b = bounds["by_label"][source["label"]]
        source.update(critical_fraction_max=b["max_ns"] / span, removable_ns=b["removable_ns"])
        if source["label"] in paired:
            source["phase_evidence"] = paired[source["label"]]
    return dict(
        schema="switch-attribution/v1",
        dominant=top,
        features=features,
        evidence_sha256=digest(doc),
        profile_sha256=doc["profile_sha256"],
        synthetic=doc["synthetic"],
        critical_ns=length,
        critical_bounds=weights,
        span_ns=span,
        unattributed_fraction=(span - length) / span,
        serial_speedup_ceiling=span / (span - saved) if saved < span else None,
        removable_chain_ns=saved,
        counts=dict(Counter(r["kind"] for r in rows)),
        source_map=sources,
        rank_tail=dict(
            matched_collectives=len(spreads),
            duration_spread_us=flow.stats(spreads) if spreads else None,
            uniquely_slowest_count=[slowest[r] for r in range(ranks)],
        ),
        memory=memory,
        scope="declared_dependencies_only",
        deployment_permitted=False,
    )
