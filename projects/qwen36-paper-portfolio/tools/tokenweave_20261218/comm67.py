"""S67. Read S43 device clocks on the evidence host, without a model or NPU.

python3 -B comm67.py "$(dirname "$D")/tw43-c1.NoiAPGH6" "$D/tw43-check.ZkyfGGwb/audit.json"

The measured matrix uses concurrent E time on one rank. F serialized the
side stream. A faster F cannot identify the cause of the E slowdown.
The conditional projections never subtract overlap directly from wall time.
"""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median
from types import ModuleType


OWNER = "tw43-c1.NoiAPGH6"
AUDIT = "6c1493762254a3f8017ac760bc3e78c8bca5b36645750add27e6b5198c31a79a"
PLAN = "365d5f4a6b932821fde88b9337b5497505760f87ffcb7564fdaecb1da08afd3e"
HELPER = "0d6d1f75bd3d9f5ef7957bf7017c6786823723c8176b434a311c717370b1d8b9"
FRAMES = ((17, 3, 7184), (35, 2, 7200), (48, 19, 7722), (55, 14, 7218))
KEYS = tuple((op, i) for op in ("gate", "down") for i in range(3))
SIDE = ("O0", "O1", "O2", "Down0", "Down1", "Down2")
FLOOR = .261
EPS = .002
# Field, target projections, cap by positive E-F duration difference,
# and multiplicative cost of the same six side-stream AddNorms.
MODES = {
    "norm_gate_stall": ("norm", ("gate",), False, 1.),
    "norm_gate": ("norm", ("gate",), True, 1.),
    "norm_gate_slow125": ("norm", ("gate",), True, 1.25),
    "norm_both_stall": ("norm", ("gate", "down"), False, 1.),
    "norm_both": ("norm", ("gate", "down"), True, 1.),
    "norm_both_slow125": ("norm", ("gate", "down"), True, 1.25),
    "norm_cost125_only": ("norm", (), True, 1.25),
    "tail_gate": ("tail_hccl", ("gate",), True, 1.),
    "tail_both": ("tail_hccl", ("gate", "down"), True, 1.),
    "hccl_both": ("hccl", ("gate", "down"), True, 1.),
}


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def helper(folder):
    path = folder / "sensitivity43.py"
    need(path.is_file() and not path.is_symlink(), "S43 reader missing")
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    need(sha256(raw).hexdigest() == HELPER, "S43 reader drift")
    mod = ModuleType("sensitivity43")
    mod.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), vars(mod))
    return mod


def overlap(src, comm):
    """Return separate 6x6 matrices in ms. Both endpoints use E's own clock."""
    need(len(comm) == 6 and all(a < b < c for a, b, c in comm)
         and all(left[-1] <= right[0]+EPS for left, right in zip(comm, comm[1:])),
         "SUM or AddNorm order")
    cells = {}
    for key in KEYS:
        x, y = src[key][:2]
        def size(a, b):
            return max(0., min(y, b)-max(x, a))
        hccl = [size(a, b) for a, b, c in comm]
        norm = [size(b, c) for a, b, c in comm]
        need(sum(hccl)+sum(norm) <= y-x+EPS, "overlapping side ranges")
        cells[key] = dict(hccl=hccl, norm=norm)
    return cells


def replay(src, shorten, norm_cost):
    """Keep the original residual after each node's latest predecessor."""
    end = {}
    for key, (a, b, parents) in src.items():
        old = max((src[p][1] for p in parents), default=0.)
        new = max((end[p] for p in parents), default=0.)
        duration = b-a-shorten.get(key, 0.)
        if key[0] == "ar":
            duration += norm_cost[key[1]]
        need(old <= a+EPS and duration >= -1e-8, "negative duration or readiness")
        end[key] = new + (a-old) + max(0., duration)
    return src["q", 2][1]-end["q", 2]


def evaluate(lib, e, f):
    # Also validates all six immediate F waits and both producer sequences.
    lib.evaluate(e, f)
    for z in (e, f):
        need(len(z["waits"]) == 6 and all(
             0 <= a < b < c <= w[1]+EPS and 0 <= w[0] <= w[1]+EPS
             for (a, b, c), w in zip(z["comm"], z["waits"])), "consumer wait missing")
    src, ref = lib.nodes(e), lib.nodes(f)
    need(abs(replay(src, {}, [0.]*6)) < 1e-8, "zero intervention drift")
    serial = overlap(ref, f["comm"])
    need(all(sum(z["hccl"])+sum(z["norm"]) <= EPS for z in serial.values()),
         "F has overlap")
    cells = overlap(src, e["comm"])
    for key in KEYS:
        v = cells[key]
        a, b = src[key][:2]
        x, y = ref[key][:2]
        v["duration"] = b-a
        v["delta"] = b-a-(y-x)
        v["exposure"] = dict(norm=sum(v["norm"]), hccl=sum(v["hccl"]),
                             tail_hccl=v["hccl"][2]+v["hccl"][5])
    savings = {}
    for name, (field, ops, capped, scale) in MODES.items():
        gains = {}
        for key, v in cells.items():
            if key[0] in ops:
                cap = max(0., v["delta"]) if capped else v["duration"]
                gains[key] = min(cap, v["exposure"][field])
        penalty = [(scale-1)*(c-b) for a, b, c in e["comm"]]
        savings[name] = replay(src, gains, penalty)
    for k in ("norm_gate", "norm_both"):
        need(savings[k+"_stall"]+1e-8 >= savings[k] >= savings[k+"_slow125"]-1e-8,
             "nonmonotone AddNorm exposure")
    return dict(cells=cells, savings=savings,
                norm_ms=[c-b for a, b, c in e["comm"]],
                hccl_ms=[b-a for a, b, c in e["comm"]])


def paired(lib, values):
    lib.one_sample(values)
    events = [[evaluate(lib, e, f) for e, f in zip(row["E"]["timeline"], row["F"]["timeline"])]
              for row in values]
    need(len(events) == 4 and all(len(rank) == 6 for rank in events), "rank or call coverage")
    projected = {}
    for mode in MODES:
        gain = [sum(x["savings"][mode] for x in rank) for rank in events]
        scores = {}
        for name, field in (("device", "burst_ms"), ("wall_proxy", "wall_ms")):
            before = [row["E"][field] for row in values]
            after = [x-y for x, y in zip(before, gain)]
            need(all(isfinite(v) and v > 0 for v in after), "invalid projected time")
            # Leave all work after Q2, inter-call gaps and host overhead intact.
            scores[name] = (max(before)-max(after))/6
        projected[mode] = scores
    return projected, [x for rank in events for x in rank]


def summarize(samples, orders):
    need(len(samples) == len(orders) == 12, "pair count")
    by_order = {}
    for label in ("EF", "FE"):
        group = [s for s, order in zip(samples, orders) if order.index(label[0]) < order.index(label[1])]
        need(len(group) == 6, "unbalanced orders")
        by_order[label] = median(group)
    wins = sum(s > 0 for s in samples)
    ms = median(samples)
    return dict(median_ms=ms, wins=wins, by_source_order_ms=by_order,
                clears_proxy=ms >= FLOOR and wins >= 7 and min(by_order.values()) > 0)


def matrix(events):
    report = {}
    for key in KEYS:
        rows = [v["cells"][key] for v in events]
        result = dict(duration_ms=median(v["duration"] for v in rows),
                      E_minus_F_ms=median(v["delta"] for v in rows))
        for field in ("hccl", "norm"):
            result[field+"_median_ms"] = [median(v[field][j] for v in rows) for j in range(6)]
            result[field+"_mean_ms"] = [sum(v[field][j] for v in rows)/len(rows) for j in range(6)]
            result[field+"_hits"] = [sum(v[field][j] > EPS for v in rows) for j in range(6)]
        result["total_exposure_median_ms"] = {
            k: median(v["exposure"][k] for v in rows) for k in ("hccl", "norm", "tail_hccl")}
        report[key[0]+str(key[1])] = result
    return report


def frame(lib, records, geom):
    step, layer, n = geom
    k = (n+576)//1152*384
    parts = [k, k, n-2*k]
    need(len(records) == 4 and all((r["step"], r["layer"], r["rows"]) == geom
         and r["phase"] == "paired" and r["complete"] is True and r["layout"]["pieces"] == parts
         and len(r["samples"]) == 14 for r in records), "wrong frame")
    orders, pairs, calls = [], [], []
    for i in range(2, 14):
        order = lib.ORDERS[(i-2) % 4]
        need(all("".join(r["samples"][i]["order"]) == order for r in records), "arm order")
        values = [r["samples"][i]["values"] for r in records]
        projected, events = paired(lib, values)
        pairs.append(projected)
        calls.extend(events)
        orders.append(order)
    need(len(calls) == 288, "missing rank calls")
    scenarios = {}
    for mode in MODES:
        stats = {clock: summarize([p[mode][clock] for p in pairs], orders)
                 for clock in ("device", "wall_proxy")}
        scenarios[mode] = dict(stats, clears_time_proxy=all(v["clears_proxy"] for v in stats.values()))
    durations = {s: [median(x[s][i] for x in calls) for i in range(6)] for s in ("hccl_ms", "norm_ms")}
    return dict(step=step, layer=layer, rows=n, pieces=parts, timed_rank_calls=len(calls),
                side_duration_median=durations, matrix=matrix(calls), scenarios=scenarios)


def run(owner, audit):
    need(owner.name == OWNER and not owner.is_symlink() and owner.is_dir(), "unexpected S43 owner")
    folder = owner/"results"
    need(not folder.is_symlink() and set(folder.iterdir()) ==
         {folder/f"rank-{i}.json" for i in range(4)}, "S43 rank inventory")
    lib = helper(audit.parent)
    doc = lib.read(audit, AUDIT)
    cfg = doc["config"]
    need(cfg["stage"] == "contention43" and cfg["pin"] == PLAN and cfg["ar_pieces"] == 6 and
         cfg["same_weights"] is True and cfg["instrumented"] == {"E":"C", "F":"D"} and
         doc["exact_chain_checks"] == 4544 and doc["stored_output_substitution"] is False,
         "not the sealed S43 chain")
    lib.run(owner, audit, AUDIT)
    records = [lib.read(folder/f"rank-{i}.json", pin)["frames"][4:]
               for i, pin in enumerate(doc["ranks_sha256"])]
    frames = [frame(lib, group, geom) for group, geom in zip(zip(*records), FRAMES)]
    need(len(frames) == 4, "incomplete frames")
    counts = {mode: sum(f["scenarios"][mode]["clears_time_proxy"] for f in frames) for mode in MODES}
    return dict(owner=OWNER, audit_sha256=AUDIT, plan=PLAN, rank_sha256=doc["ranks_sha256"],
                helper_sha256=HELPER, source=sha256(Path(__file__).read_bytes()).hexdigest(),
                frames=frames, side_columns=SIDE, hit_threshold_ms=EPS,
                minimum_ms=FLOOR, frames_clearing_time_proxy=counts,
                all_frames_time_proxy={k: v == 4 for k, v in counts.items()},
                mode_fields=["exposure", "affected_compute", "cap_by_positive_E_minus_F",
                             "AddNorm_duration_factor"], modes=MODES,
                limitations=["S43 Q32 E clocks, one rank at a time. F is the serialized comparison.",
                             "HCCL and AddNorm are event brackets. No kernel-level attribution.",
                             "Assume only coincident stall can be removed, no shifted or delayed contention.",
                             "Tail means only O2 and Down2 SUM. Norm slowdown changes all six AddNorms.",
                             "Fixed E residuals and SUM durations, no feedback across ranks.",
                             "Wall proxy holds E overhead fixed. Source orders are not new paired runs.",
                             "No new memory measurement, stream limit effect or 64K evidence."],
                projected_only=True, universally_bounded=False, formal=False, peak_gate_proven=False,
                model_claim=False, numerical_gate_passed=False, eligible_for_holdout=False,
                q64_measured=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("owner", type=Path)
    cli.add_argument("audit", type=Path)
    args = cli.parse_args()
    print(json.dumps(run(args.owner, args.audit), sort_keys=True, allow_nan=False))
