"""S134. Reprice the overlapped path with S43 serialized projection durations.

Offline in D/tw19wd, PYTHONPATH=$D/tw19wd:$D/tw22paper:$F
python3 -B "$F/contention134.py" "$D". No request data leaves the evidence host.
"""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median
import sys

import bound132 as b


PIN = "51b23f7a430f78cc346a5c7f0daa91d872b76fd3dc2653465b968fbe97c7f520"
FRAMES = ((17, 3, 7184), (35, 2, 7200), (48, 19, 7722), (55, 14, 7218))
OPS = ("gate", "down", "q")
MODES = ("gate", "down", "q", "signed", "faster_only", "exposed_only")
EPS = 1e-7


def need(ok, what):
    if not ok:
        raise ValueError("S134 " + what)


def deltas(e, f):
    """E minus F for the same frame, rank, repetition, stripe and operation.

    Normalize gate and down by the elapsed gate-through-down span, including
    activation and intervening gaps. Leave activation and O entirely alone.
    """
    s = b.s
    a, ref = s.nodes(e), s.nodes(f)
    result = {}
    for i in range(3):
        mlp = a["down", i][1]-a["gate", i][0]
        for op in OPS:
            x, y = a[op, i][:2]
            u, v = ref[op, i][:2]
            touch = lambda p, q: max(0., min(y, q)-max(x, p))
            overlap = sum(touch(p, q) for p, _, q in e["comm"])
            need(overlap <= y-x+s.EPS and
                 sum(max(0., min(v, q)-max(u, p)) for p, _, q in f["comm"]) <= s.EPS,
                 "invalid side-stream overlap")
            result[op, i] = (y-x-(v-u), min(overlap, y-x), y-x if op == "q" else mlp)
    return a, result


def borrow(delta, mode):
    need(mode in MODES, "scenario")
    return {k: (min(max(d, 0.), concurrent) if mode == "exposed_only" else
                max(d, 0.) if mode in ("faster_only", k[0]) else
                d if mode == "signed" else 0.) for k, (d, concurrent, _) in delta.items()}


def chain(nodes, amounts):
    # All measured E gaps and collective durations stay unchanged.
    shift = {}
    for k, (x, y, parents) in nodes.items():
        prev = max((nodes[p][1] for p in parents), default=0.)
        new = max((nodes[p][1]-shift[p] for p in parents), default=0.)
        value = amounts.get(k, 0.)
        need(isfinite(value) and value <= y-x+EPS, "negative duration")
        shift[k] = prev-new+value
    return shift["q", 2]


def fit(records):
    """Fit fractions on 12 pairs x 6 chains separately per TP rank.

    C/D have no internal markers. E/F provide marker pairs only. All four
    arms use the real six HCCL calls. Do not mix the C/D and E/F clocks.
    """
    audit = b.s.frame(records)
    totals = []
    summary = {k: [] for k in MODES}
    for i in range(2, 14):
        rows = [rank["samples"][i]["values"] for rank in records]
        original = [row["E"]["burst_ms"] for row in rows]
        shifts = {m: [] for m in MODES}
        for rank, row in enumerate(rows):
            calls = [deltas(e, f) for e, f in zip(row["E"]["timeline"], row["F"]["timeline"])]
            if i == 2:
                totals.append([])
            totals[rank].extend(d for _, d in calls)
            for mode in MODES:
                shifts[mode].append(sum(chain(a, borrow(d, mode)) for a, d in calls))
        for mode, savings in shifts.items():
            after = [x-y for x, y in zip(original, savings)]
            need(len(after) == 4 and min(after) > 0, "burst")
            summary[mode].append((max(original)-max(after))/b.s.N)
    rates = []
    for rows in totals:
        need(len(rows) == 72, "missing calls")
        rate = {}
        for mode in MODES:
            changes = [borrow(d, mode) for d in rows]
            rate[mode] = {}
            for i in range(3):
                for name, keys in (("mlp", ("gate", "down")), ("q", ("q",))):
                    extra = sum(c[k, i] for c in changes for k in keys)
                    base = sum(d[keys[0], i][2] for d in rows)
                    need(base > 0 and extra <= base+EPS, "transfer fraction")
                    rate[mode][name, i] = extra/base
        rates.append(rate)
    direct = audit["ms_per_call"]
    return rates, dict(rows=audit["rows"], measured_serial_penalty_ms={
        "device": direct["serial_extra_device"], "wall": direct["serial_extra_wall"]},
        counterfactual_saved_ms={m: median(x) for m, x in summary.items()})


def sources(d):
    owner = d.parent/"tw43-c1.NoiAPGH6"
    path = d/"tw43-check.ZkyfGGwb/audit.json"
    b.s.run(owner, path, b.S43)
    doc = b.sealed(path, b.S43)
    need(doc["config"]["instrumented"] == {"E": "C", "F": "D"}
         and doc["config"]["same_weights"] is True, "arm identity")
    records = [b.sealed(owner/"results"/f"rank-{i}.json", h)["frames"][4:]
               for i, h in enumerate(doc["ranks_sha256"])]
    result, info = {}, []
    for (step, layer, n), group in zip(FRAMES, zip(*records)):
        need(all((r["step"], r["layer"], r["rows"]) == (step, layer, n) and
                 r["phase"] == "paired" for r in group), "source frame")
        result[n], report = fit(group)
        info.append(dict(report, layer=layer))
    need(len(result) == 4, "calibration frames")
    return result, info


def window(e, effects, mode, free_comm=False):
    """Apply four layer-specific changes to E-style consumer deadlines.

    S71/S127 expose one combined MLP interval. Never subtract the raw S43
    time from it. Its fractional counterfactual includes the untouched act.
    """
    saved = 0.
    for layer, rates in zip(range(2, 6), effects):
        spans = b.c.spans(e, layer)
        main = side = 0.
        joins = []
        p = str(layer)+"/"
        def stamp(key):
            return e[p+key]
        prev = stamp("begin")
        for j in range(9):
            if j >= 3:
                wait = stamp(f"wait.{j-3}.start")
                lim, advance = joins[j-3]
                main = max(wait, lim)-max(wait-main, lim-advance)
            kind = ("o", "mlp", "q")[j//3]
            n = j % 3
            length, overlap = spans[kind+str(n)]
            change = rates.get((kind, n), 0.)*length
            if mode == "exposed_only":
                change = min(change, overlap)
            need(isfinite(change) and change <= length+EPS, "range")
            main += change
            if j < 6:
                producer = stamp(f"{kind}.{n}.end")
                prefix = f"ar{1+j//3}.{n}"
                end = stamp(prefix+".end")
                side = max(producer, prev)-max(producer-main, prev-side)
                if free_comm:
                    side += end-stamp(prefix+".start")
                joins.append((end, side))
                prev = end
        saved += main
    need(len(effects) == 4 and isfinite(saved) and saved < e["done"], "incomplete projection")
    return saved


def screen(samples, targets, rates):
    prepared = b.prepare(samples)
    before = mean(t for t, _ in prepared)
    def gain(dense, gdn, mode, free_comm):
        changes = []
        for group in samples:
            base, future = [], []
            for rank, (e, full) in enumerate(group):
                # O2 -> ordinary QKV3, next three feed GDN. Offsets +8
                # preserve these roles. Never rematch based on a timing.
                effect = [rates[n][rank][mode] for n in (dense, gdn, gdn, gdn)]
                proposed = window(e, effect, mode, free_comm)
                base.append(full)
                future.append(full-proposed)
            changes.append(max(base)-max(future))
        return mean(changes)
    stats = {}
    for mode in MODES+("faster_with_free_SUM_Norm",):
        free = mode == "faster_with_free_SUM_Norm"
        vals = [gain(d, g, "faster_only" if free else mode, free)
                for d in (7200, 7218) for g in (7184, 7722)]
        stats[mode] = dict(min_ms=min(vals), mean_ms=mean(vals), max_ms=max(vals),
                           residual_at_best_ms={k: target-max(vals) for k, target in targets.items()})
    best = stats["faster_only"]
    need(stats["exposed_only"]["min_ms"] >= -EPS
         and all(best["mean_ms"]+EPS >= stats[k]["mean_ms"] for k in MODES)
         and stats["faster_with_free_SUM_Norm"]["mean_ms"]+EPS >= best["mean_ms"],
         "scenario monotonicity")
    return dict(windows=len(samples), slow_rank_mean_ms=before, required_ms=targets,
                projected_saved_ms=stats)


def run(d):
    need(d.is_absolute() and d.resolve(strict=True) == d, "evidence root")
    for mod in (b, b.c, b.l, b.r, b.s):
        path = Path(mod.__file__)
        need(sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
             == (PIN if mod is b else b.PINS[path.name]), "reader pin")
    rates, info = sources(d)
    wall = b.sealed(d/"tw65-budget.G2ooYd9s/report.json", b.WALL)
    tail = b.sealed(d/"tw98-sense.jfdHJKb2/report.json", b.S98)
    q32 = b.q32(d/"tw127-active.9L294e92", b.S127)
    q64 = b.q64(d)
    return dict(S43=info, S127=screen(q32, b.targets(wall, tail, "Q32"), rates),
                S71=screen(q64, b.targets(wall, tail, "Q64"), rates),
                notes=[
                    "Measured D-C is the cost of serializing all six exchanges. Positive is slower.",
                    "Other values are projected E savings. Positive is faster. E dependency edges retained.",
                    "signed borrows all paired F GateUp, Down, Q durations including slowdowns.",
                    "faster_only clips per-call slowdowns. gate/down/q each isolate one such change.",
                    "exposed_only also caps positive relief by original SUM+Norm overlap on both traces.",
                    "One separate optimistic scenario removes SUM+Norm jointly. No scenario is additive.",
                    "Each source rank and stripe uses ratio of sums over 72 pairs. No timing-based matching.",
                    "Q32-only source. Two dense and two GDN heights imply four alternative transfers.",
                    "No equality of transferred heights, clocks, streams or schedule across runs assumed.",
                    "S71 applies Q32 ratios to measured Q64 windows, not a Q64 serialized measurement.",
                    "Original activation, O, BA, attention and GDN retained. No inter-rank feedback modeled."],
                formal=False, numerical_gate_passed=False, model_claim=False, causal=False,
                throughput_claim=False, new_inference=False)


if __name__ == "__main__":
    try:
        need(len(sys.argv) == 2, "one evidence root")
        print(json.dumps(run(Path(sys.argv[1])), sort_keys=True, allow_nan=False))
    except Exception as exc:
        f = exc.__traceback__
        while f.tb_next:
            f = f.tb_next
        print(json.dumps(dict(status="incomplete_evidence", error=type(exc).__name__,
                              source=Path(f.tb_frame.f_code.co_filename).name, line=f.tb_lineno)))
        raise SystemExit(3)
