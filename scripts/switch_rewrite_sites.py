"""Cross-check runtime Python call sites against observed launches and aligned kernel signatures."""

from collections import Counter, defaultdict
import hashlib
from pathlib import Path

from switch_graph import check_silu_mul_site
from switch_trial import digest, require
from switch_tuning import bound_sha

LABEL = "silu_mul"


def _source(path):
    require(path is not None, "need the pinned model source for runtime calls")
    path = Path(path)
    require(
        path.suffix == ".py" and path.is_file() and path.stat().st_size <= 4 * 1024**2,
        "invalid runtime source",
    )
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return raw.decode("utf-8-sig"), hashlib.sha256(raw).hexdigest()


def freeze(label, path):
    require(label == LABEL, "unsupported runtime call recorder")
    return dict(label=label, sha256=_source(path)[1])


def check(spec):
    require(
        type(spec) is dict
        and spec.keys() == {"label", "sha256"}
        and spec["label"] == LABEL
        and bound_sha(spec["sha256"]),
        "invalid runtime site specification",
    )


class Sites:
    """One trusted source snapshot per replay. Never load code named in a trace."""

    def __init__(self, spec, path):
        check(spec)
        self.text, self.sha = _source(path)
        require(spec["sha256"] == self.sha, "runtime source changed")
        self.line = None

    def verify(self, group, record, devices, metadata, calls):
        require(type(calls) is list, "missing runtime calls")
        require(
            not any(m.get("incomplete_gate") for m in metadata.values()),
            "unverified gate signature",
        )
        expected = {
            d["id"]: d
            for d in devices
            if d["kind"] == "compute" and d["label"] in (LABEL, "silu", "mul")
        }
        launches = {r["id"]: r for r in record["host"] if r["kind"] == "launch"}
        fields = {
            "launch_id",
            "device_ids",
            "label",
            "shape",
            "dtype",
            "line",
            "sha256",
            "observed_ns",
        }
        seen, used, rows = set(), set(), []
        for call in calls:
            require(type(call) is dict and call.keys() == fields, "invalid runtime call fields")
            h, t, line = call["launch_id"], call["observed_ns"], call["line"]
            require(
                type(h) is str
                and h in launches
                and h not in used
                and type(t) is int
                and launches[h]["start_ns"] <= t < launches[h]["end_ns"]
                and call["label"] == LABEL
                and call["sha256"] == self.sha
                and type(line) is int
                and line > 0,
                "wrong runtime source, clock or launch",
            )
            if self.line is None:
                check_silu_mul_site(self.text, line)
                self.line = line
            require(line == self.line, "runtime source line drift")
            used.add(h)
            ids = call["device_ids"]
            require(type(ids) is list and ids, "runtime call without a device task")
            location = set()
            for key in ids:
                require(
                    type(key) is str and key in expected and key not in seen,
                    "unexpected or reused runtime device task",
                )
                seen.add(key)
                parents = set(record["device_deps"][key])
                require(parents.intersection(launches) == {h}, "ambiguous launch dependency")
                d, m = expected[key], metadata[key]
                require(
                    m["shape"]
                    and m["dtype"]
                    and digest(m["shape"]) == digest(call["shape"])
                    and m["dtype"] == call["dtype"],
                    "runtime and device signature mismatch",
                )
                location.add((d["rank"], d["step"]))
            require(len(location) == 1, "runtime call crosses workers or steps")
            labels = [expected[k]["label"] for k in ids]
            split = labels == ["silu", "mul"]
            require(
                all(k == LABEL for k in labels)
                or (split and ids[0] in record["device_deps"][ids[1]]),
                "need a fused task or explicit SiLU to Mul data dependency",
            )
            rank, step = location.pop()
            slots = group["execution"]["ranks"][rank]["steps"][step]["slots"]
            rows.append(
                dict(
                    line=line,
                    sha256=self.sha,
                    shape=call["shape"],
                    dtype=call["dtype"],
                    rank=rank,
                    step=step,
                    phase=_phase(slots),
                    segments=len(ids),
                    execution="split" if split else "fused_label",
                )
            )
        # A standalone Mul is allowed. A skipped gate or ambiguous SiLU is not.
        require(
            all(key in seen or d["label"] == "mul" for key, d in expected.items()),
            "unmapped target device task",
        )
        return rows, seen


def _phase(slots):
    count = sum(s[1] > 0 for s in slots)
    return "prefill" if count == len(slots) else "mixed" if count else "decode"


def coverage(group, calls):
    """Compare logical calls within one active TP group. Never pool replicas or steps."""
    per_step = defaultdict(Counter)
    for call in calls:
        key = call["rank"], call["step"]
        per_step[key][tuple(call["shape"]), call["dtype"]] += 1
    peers = defaultdict(list)
    phases = {p: Counter() for p in ("prefill", "mixed", "decode")}
    for rank in group["execution"]["ranks"]:
        for index, step in enumerate(rank["steps"]):
            observed = per_step.pop((rank["rank"], index), Counter())
            phase = _phase(step["slots"])
            peers[rank["replica"], rank["stage"], index, phase].append(observed)
            counts = phases[phase]
            counts["active_steps"] += 1
            counts["missing_steps"] += int(not observed)
            counts["calls"] += sum(observed.values())
    require(not per_step, "site outside active rank steps")
    for (_, _, _, phase), lanes in peers.items():
        if len(lanes) > 1:
            phases[phase]["tp_groups"] += 1
            phases[phase]["tp_disagreements"] += int(any(r != lanes[0] for r in lanes[1:]))
    return phases


def coverage_summary(samples):
    """The measured groups carry counts only. Coverage is a gate, never a gain label."""
    keys = ("active_steps", "missing_steps", "calls", "tp_groups", "tp_disagreements")
    phases = {
        phase: {k: sum(s["site_coverage"][phase][k] for s in samples) for k in keys}
        for phase in ("prefill", "mixed", "decode")
    }
    totals = {k: sum(p[k] for p in phases.values()) for k in keys}
    return dict(
        **totals,
        phases=phases,
        complete=bool(totals["active_steps"])
        and not totals["missing_steps"]
        and not totals["tp_disagreements"],
    )


def summary(samples, graph):
    """Call counts are independent of the number of segments per launch."""
    groups = defaultdict(list)
    for s in samples:
        for r in s["sites"]:
            groups[r["sha256"], r["line"], tuple(r["shape"]), r["dtype"]].append(r)
    result = []
    for (sha, line, shape, dtype), rows in sorted(groups.items()):
        result.append(
            dict(
                label=LABEL,
                path="@model",
                sha256=sha,
                line=line,
                shape=list(shape),
                dtype=dtype,
                calls=len(rows),
                task_segments=sum(r["segments"] for r in rows),
                ranks=len({r["rank"] for r in rows}),
                phases=dict(Counter(r["phase"] for r in rows)),
                executions=dict(Counter(r["execution"] for r in rows)),
                runtime_site_correlated=True,
                automatic_patch=False,
            )
        )
    stats = graph["by_label"].get(LABEL)
    if len(result) == 1 and stats:
        result[0].update(
            critical_fraction=stats["lower_ns"] / graph["span_ns"],
            critical_fraction_max=stats["upper_ns"] / graph["span_ns"],
            removable_ns=stats["removable_ns"],
            removable_lower_ns=stats["removable_lower_ns"],
        )
    return result


def opportunity(data, control):
    """Route only a fully correlated, unambiguous cross-width target to offline code review."""
    native = data["primary"][control]
    if "runtime_sites" not in native:
        return None
    cells = [r["arms"][control] for r in data["sections"]["batches"]]
    for cell in [native, *cells]:
        if (
            not cell["site_coverage"]["complete"]
            or cell["dominant"] != "compute"
            or len(cell["runtime_sites"]) != 1
            or not cell["hotspots"]
            or cell["hotspots"][0]["label"] != LABEL
        ):
            return None
        row, hot = cell["runtime_sites"][0], cell["hotspots"][0]
        if (
            not row.get("removable_lower_ns")
            or row["task_segments"] != hot["calls"]
            or hot["shape"] != row["shape"]
            or hot["dtype"] != row["dtype"]
        ):
            return None
    row = native["runtime_sites"][0]
    # Supplemental groups may veto a single-shape route, never increase its credit.
    for width in data["sections"]["coverage"]:
        tail = width["arms"][control]
        if not tail["site_coverage"]["complete"] or len(tail["runtime_sites"]) != 1:
            return None
        site = tail["runtime_sites"][0]
        if any(site[k] != row[k] for k in ("sha256", "line", "shape", "dtype")):
            return None
    if data["overrun_ns"] or row["ranks"] != len(native["exposure"]["ranks"]):
        return None
    return dict(
        source=row,
        span_ns=native["chain"]["span_ns"],
        error_ns=native["chain"]["error_ns"],
        scope="offline_review_only",
        synthetic=data["synthetic"],
        service_evidence=False,
        deployment_permitted=False,
    )
