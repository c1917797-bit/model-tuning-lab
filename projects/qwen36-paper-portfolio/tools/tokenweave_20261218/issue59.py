"""Replay a different GateUp issue order on pinned S43 Q32 device clocks.

python3 -B issue59.py "$r/tw43-c1.NoiAPGH6" "$D/tw43-check.ZkyfGGwb/audit.json"

Keep all six original SUM + AddNorm pairs. Only G1 and SwiGLU1 move before
Down0, without joining GEMMs. F timings do not establish causal speedups.
The wall estimate holds E host overhead fixed. No new wall time, memory
peak, distributed synchronization or numerical result is measured here.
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
FRAMES = [(17, 3, 7184), (35, 2, 7200), (48, 19, 7722), (55, 14, 7218)]
MODES = ("conservative", "optimistic")
FLOOR = .261
EPS = .002


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def helper(folder):
    path = folder/"sensitivity43.py"
    need(not path.is_symlink() and path.is_file(), "missing S43 helper")
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    need(sha256(raw).hexdigest() == HELPER, "S43 helper drift")
    mod = ModuleType("sensitivity43")
    mod.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), vars(mod))
    return mod


def graph(moved):
    """Feed each SUM immediately from its producer in original side-stream order."""
    out = {}
    main = side = None
    mlp = [("gate", 0), ("act", 0), ("down", 0), ("gate", 1), ("act", 1),
           ("down", 1), ("gate", 2), ("act", 2), ("down", 2)]
    if moved:
        mlp[2:5] = [("gate", 1), ("act", 1), ("down", 0)]
    for key in [("o", i) for i in range(3)] + mlp + [("q", i) for i in range(3)]:
        role, i = key
        deps = [main] if main else []
        if role in ("gate", "q"):
            deps.append(("ar", i if role == "gate" else 3+i))
        elif role in ("act", "down"):
            deps.append(("gate" if role == "act" else "act", i))
        need(all(p in out for p in deps), "missing producer")
        out[key] = list(dict.fromkeys(deps))
        main = key
        if role in ("o", "down"):
            ar = ("ar", i if role == "o" else 3+i)
            out[ar] = [main, side] if side else [main]
            side = ar
    need([k[1] for k in out if k[0] == "ar"] == list(range(6)), "collective order")
    return out


OLD, NEW = graph(False), graph(True)


def replay(src, deps, gain=0.):
    """Retain the measured gap after original readiness, even on a moved node."""
    need(list(src) == list(OLD) and all(src[k][2] == v for k, v in OLD.items()),
         "original graph mismatch")
    out = {}
    for key, parents in deps.items():
        a, b, prev = src[key]
        ready = max((src[x][1] for x in prev), default=0.)
        new_ready = max((out[x][1] for x in parents), default=0.)
        start = new_ready + (a - ready)
        duration = b - a - (gain if key == ("gate", 1) else 0.)
        need(start+EPS >= new_ready and duration > 0, "projected dependency violation")
        out[key] = (start, start + duration)
    return out


def evaluate(lib, e, f):
    # The pinned sensitivity reader also enforces that all six F waits
    # serialized their successors, not just the second GateUp.
    lib.evaluate(e, f)
    src, serial = lib.nodes(e), lib.nodes(f)
    base = replay(src, OLD)
    need(all(abs(base[k][i]-src[k][i]) < 1e-8 for k in src for i in range(2)),
         "zero-intervention drift")
    for row in (e, f):
        for i, (start, end, done) in enumerate(row["comm"]):
            need(start < end < done and done <= row["waits"][i][1]+EPS,
                 "unobserved consumer dependency")
    def span(x):
        return x[1]-x[0]
    def coincident(times, key):
        a, b = times[key]
        # S43 comm records [SUM start, SUM end, Norm end] on one rank.
        return sum(max(0., min(b, times["ar", j][0]+stop-start) -
                       max(a, times["ar", j][0]))
                   for j, (start, stop, _) in enumerate(e["comm"]))
    key = ("gate", 1)
    gain = max(0., span(src[key])-span(serial[key]))
    result = dict(gate1_borrowed_ms=gain, old_gate1_hccl_ms=coincident(base, key),
                  old_down1_hccl_ms=coincident(base, ("down", 1)))
    for mode in MODES:
        changed = replay(src, NEW, gain if mode == "optimistic" else 0.)
        # All original unobserved work after Q2 is left in the E burst.
        result[mode] = base["q", 2][1]-changed["q", 2][1]
        result[mode+"_gate1_hccl_ms"] = coincident(changed, key)
        result[mode+"_down1_hccl_ms"] = coincident(changed, ("down", 1))
    need(result["optimistic"] >= result["conservative"]-1e-8,
         "faster Gate1 delayed the chain")
    return result


def scratch(pieces):
    """Live MLP temporaries only, BF16 columns from tw_inputs.shapes.

    Count Up until SwiGLU has produced Act, and Act until Down is produced.
    A delayed Down also defers allocations from its AR. Do not equate this
    local payload with an increase in the entire chain's allocator peak.
    """
    def peak(deps):
        active = {}
        high = 0
        for op, i in deps:
            if op in ("gate", "act", "down"):
                active[op, i] = 2*pieces[i]*dict(gate=8704, act=4352, down=5120)[op]
                high = max(high, sum(active.values()))
                if op == "act":
                    del active["gate", i]
                if op == "down":
                    del active["act", i], active["down", i]
        need(not active, "scratch lifetime")
        return high
    old, new = peak(OLD), peak(NEW)
    return dict(control_mlp_payload_bytes=old, moved_mlp_payload_bytes=new,
                payload_peak_delta_bytes=new-old, extra_act0_at_gate1_bytes=2*4352*pieces[0],
                allocator_peak_change_bytes=None, allocator_gate_proven=False)


def paired(lib, rows):
    lib.one_sample(rows)
    events = [[evaluate(lib, e, f) for e, f in zip(v["E"]["timeline"], v["F"]["timeline"])]
              for v in rows]
    flat = [x for rank in events for x in rank]
    need(len(flat) == 24, "four ranks x six calls required")
    result = {}
    for name in MODES:
        changes = [sum(x[name] for x in rank) for rank in events]
        values = {}
        for clock, field in (("device", "burst_ms"), ("wall_proxy", "wall_ms")):
            before = [v["E"][field] for v in rows]
            after = [a-b for a, b in zip(before, changes)]
            need(min(after) > 0 and all(map(isfinite, after)), "nonphysical burst")
            values[clock] = (max(before)-max(after))/6
        result[name] = values
    return result, flat


def summarize(saved, orders):
    groups = {pair: [s for s, order in zip(saved, orders)
                     if order.index(pair[0]) < order.index(pair[1])] for pair in ("EF", "FE")}
    need(len(saved) == 12 and all(len(g) == 6 for g in groups.values()), "unbalanced orders")
    by_order = {pair: median(g) for pair, g in groups.items()}
    wins = sum(d > 0 for d in saved)
    return dict(median_ms=median(saved), wins=wins, by_source_order_ms=by_order, paired_ms=saved,
                clears_proxy=median(saved) >= FLOOR and wins >= 7 and min(by_order.values()) > 0)


def frame(lib, records, geom):
    step, layer, n = geom
    k = (n+576)//1152*384
    parts = [k, k, n-2*k]
    need(len(records) == 4 and all((r["step"], r["layer"], r["rows"]) == geom and
         r["phase"] == "paired" and r["complete"] is True and r["layout"]["pieces"] == parts and
         len(r["samples"]) == 14 for r in records), "wrong frame")
    orders, pairs, all_events = [], [], []
    for i in range(2, 14):
        order = lib.ORDERS[(i-2) % 4]
        need(all("".join(r["samples"][i]["order"]) == order for r in records), "arm order")
        values = [r["samples"][i]["values"] for r in records]
        result, events = paired(lib, values)
        pairs.append(result)
        all_events.extend(events)
        orders.append(order)
    need(len(all_events) == 288, "event coverage")
    observed_peaks = {arm: max(r["samples"][i]["values"][arm]["peak"]
                              for r in records for i in range(2, 14)) for arm in "CDEF"}
    totals = {}
    for mode in MODES:
        stats = {clk: summarize([p[mode][clk] for p in pairs], orders)
                 for clk in ("device", "wall_proxy")}
        totals[mode] = dict(stats, clears_time_proxy=all(x["clears_proxy"] for x in stats.values()))
    return dict(step=step, layer=layer, rows=n, pieces=parts, timed_rank_calls=len(all_events),
                measured_regular_peak_bytes=observed_peaks, memory=scratch(parts),
                per_call_median_ms={key: median(r[key] for r in all_events)
                                    for key in all_events[0] if key not in MODES},
                remaining_gate1_overlap_calls=sum(x["optimistic_gate1_hccl_ms"] > EPS for x in all_events),
                **totals)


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
    proxy = {mode: all(f[mode]["clears_time_proxy"] for f in frames) for mode in MODES}
    return dict(owner=OWNER, audit_sha256=AUDIT, plan=PLAN, rank_sha256=doc["ranks_sha256"],
                helper_sha256=HELPER, source=sha256(Path(__file__).read_bytes()).hexdigest(),
                frames=frames, all_frames_time_proxy=proxy, minimum_ms=FLOOR,
                conservative="E durations unchanged", optimistic="only G1 uses min(E,F)",
                side_order="O0 O1 O2 D0 D1 D2, SUM then AddNorm each",
                mlp_order="G0 S0 G1 S1 D0 D1 G2 S2 D2",
                limitations=["wall keeps E overhead", "EF order is not a new candidate pair",
                             "no new allocator measurement", "fixed per-rank communication durations",
                             "contention can move to Down1", "no Q64 frames"],
                projected_only=True, formal=False, peak_gate_proven=False, model_claim=False,
                numerical_gate_passed=False, eligible_for_holdout=False, q64_measured=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("owner", type=Path)
    cli.add_argument("audit", type=Path)
    args = cli.parse_args()
    print(json.dumps(run(args.owner, args.audit), sort_keys=True, allow_nan=False))
