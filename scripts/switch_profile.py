"""Offline, rank-local msprof screening. Never grant a device or launch a model."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import statistics


_PATH = (
    Path(__file__).resolve().parents[1] / "projects/qwen38-stable30-20261221/analysis/msprof20.py"
)
_SPEC = importlib.util.spec_from_file_location("switch_msprof20", _PATH)
ms = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ms)

KINDS = {"compute": "compute", "comm": "communication", "dma": "memory"}
FEATURES = (*KINDS.values(), "gap")
_base_headers = ms.headers


def _headers(reader):
    # Some op_summary exporters supply OP Type only. Keep the upstream
    # kernel/op/task/name precedence when there is an actual name column.
    h = _base_headers(reader)
    if "optype" in h:
        h.setdefault("name", h["optype"])
    return h


# This private parser instance is not installed into sys.modules.
ms.headers = _headers
_base_classify = ms.classify


def _classify(name, kind, op):
    family, label = _base_classify(name, kind, op)
    # Upstream groups names containing "rmsnorm" together. Split only an
    # explicit gated operation, before any rank-local counters are merged.
    gate = "rmsnormgated"
    if family == "compute" and ms.key(op or name) == gate:
        return family, "rms_norm_gated"
    return family, label


ms.classify = _classify


def _sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def _manifest(root, files):
    rows = []
    for path in sorted(files):
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError("outside capture")
        # Bind the directory layout, including rank remapping, without publishing names.
        identity = hashlib.sha256(path.relative_to(root).as_posix().encode()).hexdigest()
        rows.append(dict(file_id=identity, size=path.stat().st_size, sha256=_sha(path)))
    return rows


def _signature(shapes, types, *, norm=False, unary=False):
    """Gated normalization also needs the actual one-dimensional scale operand."""
    parts = shapes.strip(' "\t').split(";")
    dtypes = types.strip(' "\t').split(";")
    if norm and unary:
        return None, None
    arity = 1 if unary else 3 if norm else 2
    if len(parts) != arity or len(dtypes) != arity:
        return None, None
    names = {
        "float": "float32",
        "float32": "float32",
        "fp32": "float32",
        "float16": "float16",
        "fp16": "float16",
        "bfloat16": "bfloat16",
        "bf16": "bfloat16",
    }
    dtype = [names.get(ms.key(s).removeprefix("dt")) for s in dtypes]
    dims = [s.strip(' "[]()').replace(" ", "") for s in parts]
    if (
        (not unary and dims[0] != dims[1])
        or not re.fullmatch(r"[1-9]\d{0,7}(,[1-9]\d{0,7}){0,4}", dims[0])
        or not dtype[0]
        or (not unary and dtype[0] != dtype[1])
        or (
            norm
            and (
                len(dims[0].split(",")) != 2
                or dims[2] != dims[0].split(",")[1]
                or dtype[0] != dtype[2]
            )
        )
    ):
        return None, None
    return tuple(map(int, dims[0].split(","))), dtype[0]


def _merge(aliases, key, sig):
    # Conflicting or malformed observations stay unknown across ranks and steps.
    aliases[key] = sig if aliases.get(key, sig) == sig else (None, None)


def _aliases(observed, phases):
    merged = dict(observed.get(None, {}))  # Untimed rows cannot be assigned to any one phase.
    for phase in phases:
        for key, sig in observed.get(phase, {}).items():
            _merge(merged, key, sig)
    return merged


def _interval(row, start, duration, stop):
    """Use msprof20.read_tasks' exact unit conversion and duration-before-end rule."""
    if row[start[0]].strip().lower() in ms.MISSING:
        return None
    a = ms.ns(row, start)
    if duration and row[duration[0]].strip().lower() not in ms.MISSING:
        return a, a + ms.ns(row, duration)
    if stop and row[stop[0]].strip().lower() not in ms.MISSING:
        return a, ms.ns(row, stop)
    return None


def _metadata(files, bounds):
    """Bind supplemental operands to the same rank-local windows used for timing."""
    synthetic = False
    observed = defaultdict(dict)
    windows = {}
    for rank, steps in bounds.items():
        ordered = sorted(steps.values())
        windows[rank] = ([w[1] for w in ordered], ordered)
    for path in files:
        # A rank-local export often numbers its sole device as zero.
        mapped = next(
            (
                int(p.name.removeprefix("msprof-rank"))
                for p in path.parents
                if re.fullmatch(r"msprof-rank[0-9]+", p.name)
            ),
            None,
        )
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            h = ms.headers(reader)
            device = ms.field(h, "deviceid", "device", "rankid", "rank", required=True)
            start = ms.time_field(
                h, "taskstart", "taskstarttime", "starttime", "start", required=True
            )
            duration = ms.time_field(h, "tasktime", "taskduration", "duration")
            stop = ms.time_field(h, "taskstop", "taskendtime", "endtime", "end")
            kind = ms.field(h, "kerneltype", "tasktype", "type", required=True)
            name = ms.field(h, "kernelname", "opname", "taskname", "name", required=True)
            op = ms.field(h, "optype")
            shapes = ms.field(h, "inputshapes", "inputshape")
            data = ms.field(h, "inputdatatypes", "inputdatatype", "inputdtypes", "inputdtype")
            for row in reader:
                if not row:
                    continue
                if "synthetic" in h and row[h["synthetic"]].strip().lower() in {"1", "true"}:
                    synthetic = True
                op_name = row[op] if op is not None else ""
                norm = ms.key(op_name or row[name]) == "rmsnormgated"
                if not norm and not {ms.key(row[name]), ms.key(op_name)} & {
                    "silumul",
                    "siluandmul",
                }:
                    continue
                key = ms.classify(row[name], row[kind], op_name)
                if key[0] != "compute" or not (norm or key[1].startswith("op_")):
                    continue
                sig = _signature(
                    row[shapes] if shapes is not None else "",
                    row[data] if data is not None else "",
                    norm=norm,
                )
                interval = _interval(row, start, duration, stop)
                if interval is None:
                    _merge(observed[None], key, (None, None))
                    continue
                a, b = interval
                if a == b:  # ignored by read_tasks
                    continue
                if not windows:
                    _merge(observed["unlabeled"], key, sig)
                    continue
                rank = mapped if mapped is not None else ms.integer(row[device])
                if rank not in windows:
                    raise ValueError("inconsistent steps, phases or token counts")
                ends, ordered = windows[rank]
                i = bisect_right(ends, a)
                while i < len(ordered) and ordered[i][0] < b:
                    lo, hi, phase, _ = ordered[i]
                    # Preserve clipped timing, but don't assign a complete operator
                    # invocation to a step containing only part of that invocation.
                    value = sig if lo <= a and b <= hi else (None, None)
                    _merge(observed[phase or "unlabeled"], key, value)
                    i += 1
    return synthetic, observed


def _partition(bucket, markers):
    """Count each ns exactly once. Mixed or overlapping families stay unattributed."""
    if not markers:
        raise ValueError("step with no timed tasks")
    result = Counter(
        span=bucket.hi - bucket.lo,
        gap=bucket.hi - bucket.lo - bucket.busy["all"],
        comm_union=bucket.busy["comm"],
        compute_union=bucket.busy["compute"],
        dma_union=bucket.busy["dma"],
        comm_task_sum=bucket.sums["comm"],
        comm_compute_overlap=(bucket.busy["compute"] + bucket.busy["comm"] - bucket.busy["either"]),
    )
    active = Counter()
    prev = bucket.lo
    for time, delta, label in sorted(markers):
        n = time - prev
        if active and n:
            classes = {key[0] for key in active}
            result[next(iter(classes)) if len(classes) == 1 else "overlap"] += n
            if len(active) == 1:
                result[("exclusive", next(iter(active)))] += n
        prev = time
        active[label] += delta
        if not active[label]:
            del active[label]
    for (family, name), duration in bucket.names.items():
        if family in KINDS:
            key = (KINDS[family], name)
            result[("task", key)] += duration
            result[("segments", key)] += bucket.calls[family, name]
    if sum(result[k] for k in (*FEATURES, "unknown", "overlap")) != result["span"]:
        raise ValueError("inconsistent time partition")
    return result


def _rank(events, steps):
    if not steps:
        steps = {0: (events[0][0], max(e[1] for e in events), "unlabeled", None)}
    ordered = sorted(steps.values())
    ends = [b for _, b, _, _ in ordered]
    buckets = [(ms.Bucket(a, b), []) for a, b, _, _ in ordered]
    for a, b, family, name in events:
        i = bisect_right(ends, a)
        while i < len(ordered) and ordered[i][0] < b:
            bucket, markers = buckets[i]
            bucket.add(a, b, family, name)
            label = (KINDS.get(family, "unknown"), name)
            markers.extend([(max(a, bucket.lo), 1, label), (min(b, bucket.hi), -1, label)])
            i += 1
    by_phase = defaultdict(Counter)
    for (_, _, phase, _), (bucket, markers) in zip(ordered, buckets):
        by_phase[phase or "unlabeled"].update(_partition(bucket, markers))
    return by_phase


def _phase_timing(timelines, bounds, phases, key):
    """Commit to the exact selected intervals without publishing worker clock readings."""
    origin = stop = None
    tasks = []
    for rank, worker in enumerate(sorted(timelines)):
        windows = sorted(
            w for w in bounds.get(worker, {}).values() if (w[2] or "unlabeled") in phases
        )
        if not windows:
            return None
        if origin is None:
            origin = windows[0][0]
            stop = windows[-1][1]
        if windows[0][0] != origin:
            # Never shift independent clocks until the traces appear to agree.
            return None
        stop = max(stop, windows[-1][1])
        ends = [w[1] for w in windows]
        for start, end, family, name in timelines[worker]:
            if (family, name) != key:
                continue
            i = bisect_right(ends, start)
            if i == len(windows) or windows[i][0] >= end:
                continue
            lo, hi, phase, _ = windows[i]
            if not lo <= start < end <= hi or len(tasks) >= 100000:
                return None
            tasks.append((rank, phase or "unlabeled", start - origin, end - origin))

    def fingerprint(rows):
        data = json.dumps(sorted(rows), separators=(",", ":")).encode()
        return hashlib.sha256(data).hexdigest()

    return dict(
        span_ns=stop - origin,
        events_sha256=fingerprint(tasks),
        intervals_sha256=fingerprint((r, a, b) for r, _, a, b in tasks),
    )


def _fraction(ranks, key):
    return statistics.fmean(r[key] / r["span"] for r in ranks)


def _leader(ranks):
    values = {k: _fraction(ranks, k) for k in FEATURES}
    top = max(values, key=values.get)
    if sum(v == values[top] for v in values.values()) != 1 or values[top] <= _fraction(
        ranks, "unknown"
    ) + _fraction(ranks, "overlap"):
        return "unknown"
    return top


def _summary(ranks, aliases):
    top = _leader(ranks)
    if any(_leader([r]) != top for r in ranks):
        top = "unknown"
    features = {k: _fraction(ranks, k) for k in FEATURES}
    labels = {key[1] for r in ranks for key in r if isinstance(key, tuple) and key[0] == "task"}
    hotspots = []
    for family, name in sorted(labels):
        key = (family, name)
        frac = _fraction(ranks, ("exclusive", key))
        admission = ("compute", name) in aliases and family == "compute"
        shape, dtype = aliases[("compute", name)] if admission else (None, None)
        hotspots.append(
            dict(
                label="silu_mul" if admission and name != "rms_norm_gated" else name,
                family=family,
                shape=list(shape) if shape else None,
                dtype=dtype,
                ranks=sum(r[("task", key)] > 0 for r in ranks),
                exclusive_fraction=frac,
                task_segments=[r[("segments", key)] for r in ranks],
                task_sum_us=[ms.us(r[("task", key)]) for r in ranks],
                serial_speedup_ceiling=1 / (1 - frac) if frac < 1 else None,
            )
        )
    hotspots.sort(key=lambda h: -h["exclusive_fraction"])
    details = []
    for idx, r in enumerate(ranks):
        details.append(
            dict(
                rank_index=idx,
                dominant=_leader([r]),
                features={k: r[k] / r["span"] for k in FEATURES},
                **{
                    k + "_us": ms.us(r[k])
                    for k in (
                        "span",
                        "comm_task_sum",
                        "comm_union",
                        "compute_union",
                        "dma_union",
                        "comm_compute_overlap",
                        "communication",
                        "gap",
                        "unknown",
                        "overlap",
                    )
                },
            )
        )
    spans = [entry["span_us"] for entry in details]
    return dict(
        dominant=top,
        features=features,
        overlap_fraction=_fraction(ranks, "overlap"),
        unknown_fraction=_fraction(ranks, "unknown"),
        hotspots=hotspots[:20],
        ranks=details,
        rank_span_spread_us=max(spans) - min(spans),
    )


def analyze(folder: Path, *, expected_ranks: int, synchronized_layout=None):
    """Summarize one local capture, never combine independent traces or clock domains."""
    root = Path(folder).resolve()
    if not root.is_dir() or type(expected_ranks) is not int or expected_ranks < 1:
        raise ValueError("need a capture directory and positive rank count")
    files = sorted(root.rglob("*.csv"))
    for family in ms.FAMILIES:
        selected = [p for p in files if p.name.lower().startswith(family)]
        if selected:
            break
    if not selected:
        raise ValueError("no supported device-task CSV")
    warnings = []
    step_files = (
        [root / "steps.csv"]
        if (root / "steps.csv").is_file()
        else [p for p in files if p.name.lower().startswith("step_trace")]
    )
    rank_roots = {
        p for task in selected for p in task.parents if re.fullmatch(r"msprof-rank[0-9]+", p.name)
    }
    if any(not p.is_relative_to(root) for p in rank_roots):
        raise ValueError("use the whole rank directory as the capture root")
    rank_files = [path / "windows.json" for path in rank_roots if (path / "windows.json").is_file()]
    inputs = selected + step_files + rank_files
    before = _manifest(root, inputs)
    try:
        ranked = ms.ranked_capture(selected, warnings)
        if ranked is not None:
            timelines, ignored, bounds = ranked
        else:
            timelines, ignored = ms.read_tasks(selected)
            bounds = {}
        if step_files:
            if bounds:
                raise ValueError("ambiguous rank and CSV boundaries")
            bounds = ms.windows(step_files, sorted(timelines))
        synthetic, observed = _metadata(selected, bounds)
    except (IndexError, ArithmeticError, csv.Error) as exc:
        raise ValueError("invalid msprof export") from exc
    if before != _manifest(root, inputs):
        raise ValueError("capture changed during analysis")
    if bounds:
        tags = [
            {step: window[2:] for step, window in bounds.get(rank, {}).items()}
            for rank in sorted(timelines)
        ]
        if any(tag != tags[0] for tag in tags):
            raise ValueError("inconsistent steps, phases or token counts")
    else:
        warnings.append("observed_span_without_step_boundaries")
    if len(timelines) != expected_ranks:
        warnings.append("rank_count_mismatch")
    if ignored.get("untimed"):
        warnings.append("incomplete_task_timing")
    ranks = [_rank(timelines[n], bounds.get(n)) for n in sorted(timelines)]
    phases = sorted(ranks[0])
    selected_phases = [phase for phase in phases if phase not in {"warmup", "verify"}]
    if not selected_phases:
        raise ValueError("only warmup or verification windows")
    aliases = _aliases(observed, selected_phases)
    report = _summary(
        [sum((rank[p] for p in selected_phases), Counter()) for rank in ranks], aliases
    )
    report["phases"] = {p: _summary([r[p] for r in ranks], _aliases(observed, [p])) for p in phases}
    for label in ("silu_mul", "rms_norm_gated"):
        keys = [k for k in aliases if (k[1] == "rms_norm_gated") == (label == "rms_norm_gated")]
        if len(keys) == 1 and any(h["label"] == label for h in report["hotspots"]):
            timing = _phase_timing(timelines, bounds, selected_phases, keys[0])
            if timing is not None:
                report.setdefault("phase_timing", {})[label] = timing
    if report["dominant"] == "unknown":
        warnings.append("rank_disagreement_or_ambiguous_time")
    if any(w in warnings for w in ("rank_count_mismatch", "incomplete_task_timing")):
        for view in [report, *report["phases"].values()]:
            view["dominant"] = "unknown"
    risks = [
        "task_sums_are_not_critical_path",
        "gaps_are_unobserved_not_host_time",
        "dma_is_not_bandwidth_saturation",
        "serial_ceiling_assumes_fixed_other_intervals",
    ]
    result = dict(
        report,
        schema="switch-profile/v1",
        expected_ranks=expected_ranks,
        observed_ranks=len(ranks),
        source=family,
        warnings=warnings,
        synthetic=synthetic,
        risks=risks,
        ignored=ignored,
        included_phases=selected_phases,
        evidence_sha256=hashlib.sha256(json.dumps(before, sort_keys=True).encode()).hexdigest(),
        parser_sha256=_sha(_PATH),
        inputs=before,
        deployment_permitted=False,
    )
    if synchronized_layout is not None:
        import switch_profile_feedback

        switch_profile_feedback.seal(result, timelines, bounds, synchronized_layout)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--expected-ranks", type=int, required=True)
    args = cli.parse_args()
    print(json.dumps(analyze(args.folder, expected_ranks=args.expected_ranks), allow_nan=False))
