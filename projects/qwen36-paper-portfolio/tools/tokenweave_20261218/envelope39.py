"""Observed service-time dispersion on the sealed C clocks, separately by tier.

Run from D/tw19wd with PYTHONPATH="$D/tw19wd:$F" python3 -B - "$D" < "$F/envelope39.py".
Only O, MLP (including GateUp), Q and AR+AddNorm service durations vary.
Original stream gaps, joins, merge, BA, attention and GDN remain in place.
The best observed durations need not coexist, even within one rank. These
are neither guaranteed bounds for an implementation nor measured gains.
"""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys

import pipeline38 as p
from critical33 import check, restore_path
from tri21_flow import width


PROJ = ("o", "mlp", "q")
COMM = ("ar1", "ar2")
CASES = ("same_piece", "same_shape")
# Each lane is a separate counterfactual, never an additive attribution.
LANES = {"projection": PROJ, "communication": COMM, "joint": PROJ+COMM,
         **{op: (op,) for op in PROJ}}


def geometry(n):
    check(type(n) is int and 7168 <= n <= 8064 and n % 2 == 0, "C row count")
    k = width(n)
    return k, k, n-2*k


def bucket(tier, rank, n, ms, node, case):
    """Keep both ends of a transition, including guarded VTC path identity."""
    layer, op, piece = node
    check(tier in ("Q32", "Q64") and rank in range(4) and case in CASES,
          "tier, rank or policy")
    check(layer in range(2, 6) and op in PROJ+COMM and piece in range(3), "node")
    def kind(i):
        if i == 2:
            return "attention"
        return "gdn_vtc" if f"{i}/vtc.start" in ms else "gdn_fallback"
    # O takes the previous consumer's output. Layer 2's input is outside
    # this trace and is never pooled with another transition type.
    edge = ("unobserved" if layer == 2 else kind(layer-1), kind(layer))
    # Within this pinned C build these fixed dimensions and the actual
    # piece height identify the physical operations, including MLP's Down.
    dims = {"o": (1536, 5120), "mlp": (5120, 8704, 4352, 5120),
            "q": (5120, 3584 if layer == 2 else 4096),
            "ar1": (5120,), "ar2": (5120,)}
    return (tier, rank, n, edge, op, geometry(n)[piece], dims[op],
            piece if case == "same_piece" else None)


def services(ms):
    return {(i, op, j): ms[f"{i}/{op}.{j}.end"]-ms[f"{i}/{op}.{j}.start"]
            for i in range(2, 6) for op in PROJ+COMM for j in range(3)}


def replay(ms, reductions):
    """Advance each join by the change of max(predecessors), preserving residuals.

    The six reduction completions are serialized. Each waits for its own
    producer, and only its matching consumer acquires it. Cross-rank feedback
    is unknown. Use relative advances, never another rank's absolute clock.
    """
    durations = services(ms)
    check(all(0 <= v <= durations[k] for k, v in reductions.items()), "service reduction")
    saved = 0.
    for i in range(2, 6):
        main = comm = 0.
        completed = []
        for j in range(9):
            op, piece = PROJ[j//3], j%3
            if j >= 3:
                left = ms[f"{i}/wait.{j-3}.start"]
                right, advance = completed[j-3]
                main = max(left, right) - max(left-main, right-advance)
            main += reductions.get((i, op, piece), 0.)
            if j < 6:
                left = ms[f"{i}/{op}.{piece}.end"]
                right = completed[-1][0] if completed else ms[f"{i}/begin"]
                comm = max(left, right) - max(left-main, right-comm)
                ar = COMM[j//3]
                comm += reductions.get((i, ar, piece), 0.)
                completed.append((ms[f"{i}/{ar}.{piece}.end"], comm))
        saved += main
    check(-1e-7 <= saved < ms["done"], "rank path")
    return ms["done"]-max(0., saved)


def join(whole, remaining):
    check(len(whole) == len(remaining) == 4 and all(0 < y <= x for x,y in zip(whole,remaining)),
          "TP4 times")
    slow = max(range(4), key=remaining.__getitem__)
    return dict(saved_ms=max(whole)-remaining[slow], critical_physical=slow+2)


def evaluate(tier, groups, clock):
    """groups contain one validated C sample and the four local clocks in rank order."""
    pools = defaultdict(list)
    paths = []
    check(groups and len({s["eligible"] for s,_ in groups}) == len(groups), "duplicate sample")
    for s, records in groups:
        check(len(records) == 4, "four clocks")
        observed = [clock(ms) for ms in records]
        whole = [m["whole"] for m in observed]
        slow = max(range(4), key=whole.__getitem__)
        check(slow == s["slow_rank"] and observed[slow] == s["slow_rank_ms"]
              and whole == s["rank_whole_ms"], "measured critical rank")
        paths.append((s, whole, []))
        for rank,ms in enumerate(records):
            durations = services(ms)
            # Cross-check the generalized replay against the existing
            # fixed-fraction path on every observed rank before fitting.
            ref = restore_path(ms, lambda name, x, other: .25*x, .25)
            check(replay(ms, {}) == whole[rank] and
                  abs(replay(ms, {k:.25*v for k,v in durations.items()})+ref-whole[rank]) < 1e-6,
                  "path calibration")
            keys = {}
            for case in CASES:
                keys[case] = {k:bucket(tier,rank,s["n"],ms,k,case) for k in durations}
                for k, key in keys[case].items():
                    pools[key].append(durations[k])
            paths[-1][2].append((ms, durations, keys))

    rows = []
    for s, whole, ranks in paths:
        result = {}
        for case in CASES:
            times = {lane:[] for lane in LANES}
            comparable = improved = 0
            for ms, durations, keys in ranks:
                candidates = {k:pools[key] for k,key in keys[case].items()}
                # Suppress subtraction noise below 1e-9 ms so ties remain ties.
                cuts = {k:delta for k,v in durations.items()
                        if (delta := v-min(candidates[k])) > 1e-9}
                comparable += sum(len(x)>1 for x in candidates.values())
                improved += len(cuts)
                for lane, roles in LANES.items():
                    times[lane].append(replay(ms, {k:v for k,v in cuts.items() if k[1] in roles}))
            lanes = {lane:join(whole, values) for lane,values in times.items()}
            check(all(x["saved_ms"] <= lanes["joint"]["saved_ms"]+1e-7
                      for x in lanes.values()), "lane monotonicity")
            result[case] = dict(comparable=comparable, shortened=improved, **lanes)
        check(all(result["same_piece"][lane]["saved_ms"] <=
                  result["same_shape"][lane]["saved_ms"]+1e-7 for lane in LANES),
              "piece relaxation")
        rows.append(dict(eligible=s["eligible"], n=s["n"], piece_rows=geometry(s["n"]),
                         whole_ms=max(whole), critical_physical=s["slow_rank"]+2,
                         nodes=4*4*3*len(PROJ+COMM), **result))
    return rows


def load(d, tier):
    # Inherit audit, source, owner exit, actual rank IDs, measured critical
    # rank, cycle partition, timestamps and frame inventory from PAPER38.
    prior_rows, prior = p.samples(d, tier)
    name = "tw29-cyclec32-audit.json" if tier == "Q32" else "tw29-cyclec35-recovered.json"
    doc = json.loads(p.read(d/"tw19wd"/name, prior["audit"]))
    info = (doc["extra"] if tier == "Q32" else doc)["probe"]
    root = d.parent/prior["owner"]/"Bobs"/"q38_overlap29"
    logs = [json.loads(p.read(root/f"rank-{i}.json", h)) for i,h in enumerate(info["rank_sha256"])]
    check(len(logs) == 4 and all(r["core"] == p.b.z.CORE for r in logs)
          and len({(r["source"], r["vtc"]) for r in logs}) == 1, "C configuration")
    groups = []
    for j,s in enumerate(info["samples"]):
        group = [r["frames"][j] for r in logs]
        check(all(x["layout"] == group[0]["layout"] and x["projections"] == 63 for x in group),
              "layout or projections")
        groups.append((s, [x["ms"] for x in group]))
    clock = p.b.c.cycle32.summarize if tier == "Q32" else p.b.z.readers()[1]
    rows = evaluate(tier, groups, clock)
    check([r["whole_ms"] for r in rows] == [r["whole_ms"] for r in prior_rows], "audit replay")
    return rows, prior


def run(d):
    goals = p.goal36.summarize(*p.goal36.read_docs(), target=d)["diagnostic"]
    out = {}
    for tier in ("Q32", "Q64"):
        rows, prior = load(d, tier)
        g = goals[tier]
        check(prior["historical_steps"] == g["eligible"], "step budget drift")
        cycles = g["eligible"] * p.b.CYCLES
        trigger = 1000*p.goal36.TOKENS*(1/g["candidate_tps"]-1/(1.15*g["native_tps"]))/cycles
        target = 1000*g["gap_s"]/cycles
        check(0 < trigger < target, "trigger or goal changed")
        cases = {}
        for case in CASES:
            avg = {lane:mean(r[case][lane]["saved_ms"] for r in rows) for lane in LANES}
            cases[case] = dict(mean_saved_ms=avg, joint_if_repeated_s=avg["joint"]*cycles/1000,
                               reaches_trigger_scale=avg["joint"] >= trigger,
                               reaches_goal_scale=avg["joint"] >= target)
        out[tier] = dict(owner=prior["owner"], audit=prior["audit"], samples=rows,
                         historical_cycles=cycles, trigger_ms=trigger, target_ms=target, cases=cases)
    return dict(tiers=out, diagnostic_only=True, formal=False, throughput_claim=False,
                numerical_gate_passed=False, implementation_bound=False,
                scope="C within-tier observed dispersion only. Service minima may be incompatible. "
                      "No inter-rank feedback model. Do not add lanes, S37 or handoff estimates.")


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]).resolve(strict=True)), sort_keys=True, allow_nan=False))
