"""Audit four immutable o31.py JSONs. Python standard library only.

Independent runs have no common clock. A/B per-index maxima are an offline
screen, never a TP4 or HCCL measurement. No rank or workload is discarded.
"""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from statistics import median

EXPECTED = dict(
    source_sha256="635a872efc324283b41b317faf428b440550247f6858a62e3d85e50e36792ce0",
    frame_sha256="c0b001f525c18704bfc884af615d447f43957969a91a021b0a489a349a53db44",
    capture="8331460ac2dc1a241ab1abb1256a259aae3a367e2faf6865588d8bc0db8ee04b",
    kernel_sha256="838bedaecfa04c9ed61ec04a27f574f5e0c1fb45d652776125a6e9bea7f4f912",
    logical=0, tile=[128, 256, 256], groups=[1, 4, 8], floor_ms=0.261,
    warm_pairs=2, timed_pairs=12, burst=6, scope="three gathers and O GEMMs",
    timed_check="last three outputs in each burst", model=False, formal=False)
SHAPES = {17: (3, 7184, 2304), 35: (2, 7200, 2304),
          48: (19, 7722, 2688), 55: (14, 7218, 2304)}
FIELDS = ("wall", "device")


def check(ok, reason):
    if not ok:
        raise ValueError("O31: " + reason)


def geometry(step):
    layer, n, k = SHAPES[step]
    return dict(step=step, layer=layer, rows=n, K=1536, N=5120,
                pieces=[k, k, n-2*k], nk_weight_fmt=2,
                type="attention_o" if layer % 4 == 3 else "gdn_out")


def preflight(entry, widths):
    pieces = entry["pieces"]
    check(len(pieces) == 3, "piece coverage")
    for item, n in zip(pieces, widths):
        check((item["rows"], item["elements"]) == (n, n*5120)
              and type(item["finite"]) is bool and type(item["count"]) is int
              and 0 <= item["count"] <= n*5120
              and (item["first"] is None) == (item["count"] == 0), "piece witness")
    exact = all(p["count"] == 0 and p["finite"] for p in pieces)
    check(entry["exact"] is exact, "stale piece gate")
    return exact


def clock(pairs, field):
    a, b = ([r[arm][field+"_ms"] for r in pairs] for arm in "AB")
    diffs = [av-bv for av, bv in zip(a, b)]
    by_order = {s: median(diffs[i::2]) for i, s in enumerate(("AB", "BA"))}
    wins = sum(d > 0 for d in diffs)
    return dict(native_ms=median(a), nk_ms=median(b), wins=wins, by_order=by_order,
                paired_ms_saved=median(diffs), reduction_pct=100*(1-median(b)/median(a)),
                passed=wins >= 7 and min(by_order.values()) > 0
                and median(diffs) >= EXPECTED["floor_ms"])


def summary(pairs):
    check(len(pairs) == 12 and [p["order"] for p in pairs] == ["AB", "BA"]*6, "pairs")
    wall, device = (clock(pairs, f) for f in FIELDS)
    peaks = {a: max(r[a]["peak"] for r in pairs) for a in "AB"}
    return dict(wall=wall, device=device, peak_bytes=peaks,
                eligible=wall["passed"] and device["passed"] and peaks["B"] <= peaks["A"])


def audit_timing(timing, widths):
    pairs = timing["pairs"]
    check(0 < len(pairs) <= 14, "pair count")
    for i, row in enumerate(pairs):
        order = ("AB", "BA")[i % 2]
        check(row["order"] == order, "AB/BA order")
        for j, arm in enumerate(order):
            s = row[arm]
            check(all(type(s[f+"_ms"]) in (int, float) and isfinite(s[f+"_ms"])
                      and s[f+"_ms"] > 0 for f in FIELDS) and
                  type(s["peak"]) is int and s["peak"] >= 0, "time or peak")
            changes = s["changes"]
            check(len(changes) == 3 and all(type(c) is int and 0 <= c <= n*5120
                                             for c, n in zip(changes, widths)), "tail coverage")
            if any(changes):
                check(i == len(pairs)-1 and set(row) == {"order", *order[:j+1]}
                      and timing["exact"] is False and timing["eligible"] is False
                      and timing["rejected"] == arm, "stale last-output gate")
                return False
    check(timing["exact"] is True and len(pairs) == 14, "missing measured pair")
    check(all(timing[k] == v for k, v in summary(pairs[2:]).items()), "stale summary")
    return True


def audit_frame(f):
    required = geometry(f["step"])
    check(all(f[k] == v for k, v in required.items()) and f["source_weight_fmt"] in (2, 29),
          "projection geometry")
    hashes = f["source_digests"]
    check(set(hashes) == {"x", "wo", "o"} and
          all(re.fullmatch("[0-9a-f]{64}", s) for s in hashes.values()), "source identity")
    widths = f["pieces"]
    parent = [preflight(f[k], widths) for k in ("native", "native_nd")]
    if not all(parent):
        check(f["groups"] == [] and f["exact"] is False, "native rejection ignored")
        return
    check([g["group"] for g in f["groups"]] == EXPECTED["groups"], "group coverage")
    for g in f["groups"]:
        if preflight(g["preflight"], widths):
            ok = audit_timing(g["timing"], widths)
        else:
            check(g["timing"] is None, "timed an inexact projection")
            ok = False
        check(g["exact"] is ok, "stale group verdict")
    check(f["exact"] is all(g["exact"] for g in f["groups"]), "stale frame verdict")


def envelope(streams):
    """Align trial ordinal only. Physical executions were independent."""
    rows = []
    for group in zip(*streams):
        row = dict(order=group[0]["order"])
        for arm in "AB":
            row[arm] = {field: max(r[arm][field] for r in group)
                        for field in ("wall_ms", "device_ms", "peak")}
        rows.append(row)
    return summary(rows)


def assess(frames, index):
    group = EXPECTED["groups"][index]
    reasons = []
    timings = []
    for rank, f in enumerate(frames):
        if not f["groups"]:
            reasons.append(f"r{rank}.native")
            continue
        g = f["groups"][index]
        if not g["exact"]:
            reasons.append(f"r{rank}." + ("timed_output" if g["timing"] else "preflight"))
        else:
            timings.append(g["timing"]["pairs"][2:])
    if reasons:
        return dict(group=group, exact=False, eligible=False, reasons=reasons)
    estimates = [summary(t) for t in timings]
    slow = envelope(timings)
    for i, r in enumerate([*estimates, slow]):
        label = "slow" if i == 4 else f"r{i}"
        if r["peak_bytes"]["B"] > r["peak_bytes"]["A"]:
            reasons.append(label+".peak")
        for field in FIELDS:
            metrics = r[field]
            if metrics["wins"] < 7:
                reasons.append(label+"."+field+".wins")
            if metrics["paired_ms_saved"] < EXPECTED["floor_ms"]:
                reasons.append(label+"."+field+".floor")
            for order, gain in metrics["by_order"].items():
                if gain <= 0:
                    reasons.append(label+"."+field+"."+order)
    weakest = {}
    for field in FIELDS:
        rank = min(range(4), key=lambda i: estimates[i][field]["paired_ms_saved"])
        weakest[field] = dict(rank=rank, **estimates[rank][field])
    score = min(s[f]["paired_ms_saved"] for s in (weakest, slow) for f in FIELDS)
    return dict(group=group, exact=True, eligible=not reasons, reasons=reasons,
                by_rank=estimates, slowest_estimate=slow, weakest=weakest,
                conservative_ms_saved=score)


def choose(groups):
    eligible = [g for g in groups if g["eligible"]]
    if eligible:
        return max(eligible, key=lambda g: (g["conservative_ms_saved"], -g["group"]))["group"]
    return None


def analyze(reports):
    check(len(reports) == 4 and all(type(r["rank"]) is int for r in reports)
          and sorted(r["rank"] for r in reports) == list(range(4)), "four distinct source ranks")
    reports = sorted(reports, key=lambda r: r["rank"])
    steps = [f["step"] for f in reports[0]["frames"]]
    check(steps in ([17, 48], list(SHAPES)), "unregistered frame list")
    for r in reports:
        check(all(r[k] == v for k, v in EXPECTED.items())
              and all(r[k] == reports[0][k] for k in ("torch", "torch_npu"))
              and r["physical"] in range(2, 6), "protocol, device or source drift")
        check([f["step"] for f in r["frames"]] == steps, "different rank workloads")
        for f in r["frames"]:
            audit_frame(f)
        check(r["exact"] is all(f["exact"] for f in r["frames"]), "stale rank verdict")
    rows = []
    for i, step in enumerate(steps):
        frames = [r["frames"][i] for r in reports]
        check(len({f["source_weight_fmt"] for f in frames}) == 1, "weight format drift")
        check(len({tuple(f["source_digests"][k] for k in ("x", "wo", "o"))
                   for f in frames}) == 4, "duplicated source shard")
        groups = [assess(frames, j) for j in range(len(EXPECTED["groups"]))]
        rows.append(dict(**geometry(step), source_weight_fmt=frames[0]["source_weight_fmt"],
                         groups=groups, next_group=choose(groups)))
    physical = [r["physical"] for r in reports]
    return dict(physical_by_source_rank=physical, distinct_physical_cards=len(set(physical)),
                scope="independent single-device O projections, ordinal-aligned maxima only",
                distributed=False, formal=False, model=False, frames=rows,
                exact=all(r["exact"] for r in reports), floor_ms=EXPECTED["floor_ms"],
                eligible_steps=[r["step"] for r in rows if r["next_group"] is not None])


def unique(items):
    result = dict(items)
    check(len(items) == len(result), "duplicate JSON key")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("json", type=Path, nargs=4)
    args = cli.parse_args()
    payloads = [f.read_bytes() for f in args.json]
    reports = [json.loads(buf, object_pairs_hook=unique) for buf in payloads]
    result = analyze(reports)
    result["rank_receipts_sha256"] = {r["rank"]: sha256(buf).hexdigest()
                                      for r, buf in zip(reports, payloads)}
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    raise SystemExit(0 if result["exact"] else 2)
