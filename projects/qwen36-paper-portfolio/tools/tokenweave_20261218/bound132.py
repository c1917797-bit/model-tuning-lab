"""S132. Conditional screen for producer-side FLUX on the S38 three-piece path.

Run on the evidence host, no service or driver. From D/tw19wd, with F the
maintainer tools directory, PYTHONPATH="$D/tw19wd:$D/tw22paper:$F" \
python3 -B "$F/bound132.py" "$D". No candidate or performance credit.

The first two regular stripes and the ragged last stripe are distinct.
S43 alone separates SUM from AddNorm. The complete windows only allow an
optimistic joint SUM+AddNorm deletion. Keep consumer dependencies, earlier
collectives, observed gaps and the non-projection part of every rank.
"""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median
import sys

import critical33 as c
import cycle71_read as l
import read126 as r
import sensitivity43 as s

PINS = {
    "critical33.py": "665e78da3b50709f84ded90d0383737837047155955dce4f2b2685263744b035",
    "cycle71_read.py": "9b62a3d98a0fe18e4334d2dc0baddfd0e114bbe4eaf93fc776746a6bfe7b9a70",
    "read126.py": "d708d0f8954f1634a31daecee380f0da67fa507433daade3166deb157771830f",
    "sensitivity43.py": "0d6d1f75bd3d9f5ef7957bf7017c6786823723c8176b434a311c717370b1d8b9",
}
S43 = "6c1493762254a3f8017ac760bc3e78c8bca5b36645750add27e6b5198c31a79a"
S71 = "3d9cbf80e599053b246f8b9162a91e07105348dff9f2c4b026ed51f5d9cc5268"
S98 = "090ddf85f0a9cc80123305c1e19be0e6fa8358a3cf7c80e0344d0915511c8d2f"
S127 = "cf0c9e8e8c2f30674c2bd37de57e4f63469bb34a264c43c3bb7f1400c0ec8547"
WALL = "7e3b24bfbaf5b237caac872d855b4c09ec23c4dec3c48d2ca8daf6d8b7cd09a2"
O = frozenset((0, 1))
DOWN = frozenset((3, 4))
FRONT = O | DOWN
ALL = frozenset(range(6))
EPS = 1e-7


def need(ok, why):
    if not ok:
        raise ValueError("S132 "+why)


def sealed(path, pin):
    return json.loads(r.read(path, pin), object_pairs_hook=r.unique)


def salve(row, serial, mask, *, norm=False, relieve=False):
    """S43. Advance only eligible exchanges, leave AddNorm by default.

    'relieve' also credits faster paired F GateUp/Down durations on the
    selected stripes, keeping E's graph. This is a separate sensitivity.
    """
    a, b = s.nodes(row), s.nodes(serial)
    shift = {}
    for key, (start, end, parents) in a.items():
        advance = max((a[p][1] for p in parents), default=0.) - max(
            (a[p][1]-shift[p] for p in parents), default=0.)
        kind, j = key
        if kind == "ar" and j in mask:
            x, y, z = row["comm"][j]
            need(x <= y <= z, "inverted SUM/AddNorm clocks")
            advance += (z if norm else y)-x
        elif relieve and kind in ("gate", "down") and j in mask and 3+j in mask:
            advance += max(0., (end-start)-(b[key][1]-b[key][0]))
        need(-EPS <= advance <= end+s.EPS*len(a), "nonphysical change")
        shift[key] = advance
    return shift["q", 2]


def burst(records, mask, **kw):
    """S43 has six timed chains per rank. Reselect only at the burst end."""
    need(len(records) == 4, "burst rank count")
    base, after = [], []
    for arm in records:
        e, f = arm["E"], arm["F"]
        need(len(e["timeline"]) == len(f["timeline"]) == s.N, "burst length")
        before = e["burst_ms"]
        delta = sum(salve(x, y, mask, **kw) for x, y in zip(e["timeline"], f["timeline"]))
        need(isfinite(before) and 0 <= delta+EPS and before > delta, "invalid projected burst")
        base.append(before)
        after.append(before-delta)
    return (max(base)-max(after))/s.N


def chain43(d):
    owner = d.parent/"tw43-c1.NoiAPGH6"
    path = d/"tw43-check.ZkyfGGwb/audit.json"
    original = s.run(owner, path, S43)
    doc = sealed(path, S43)
    records = [sealed(owner/"results"/f"rank-{i}.json", h)["frames"][4:]
               for i, h in enumerate(doc["ranks_sha256"])]
    result = []
    for frame, ranks in zip(original["frames"], zip(*records)):
        need(s.frame(ranks) == frame, "S43 rank drift")
        cases = []
        for i in range(2, 14):
            rows = [rank["samples"][i]["values"] for rank in ranks]
            cases.append(dict(front_O_SUM=burst(rows, O), front_Down_SUM=burst(rows, DOWN),
                              front_SUM=burst(rows, FRONT), all_SUM=burst(rows, ALL),
                              front_SUM_norm=burst(rows, FRONT, norm=True),
                              all_SUM_norm=burst(rows, ALL, norm=True),
                              front_SUM_and_faster_serial_GateUp_Down=burst(rows, FRONT, relieve=True)))
        for x in cases:
            need(max(x["front_O_SUM"], x["front_Down_SUM"]) <= x["front_SUM"]+EPS
                 and x["front_SUM"] <= min(x["front_SUM_norm"], x["all_SUM"],
                       x["front_SUM_and_faster_serial_GateUp_Down"])+EPS
                 and max(x["front_SUM_norm"], x["all_SUM"]) <= x["all_SUM_norm"]+EPS,
                 "S43 nesting")
        result.append(dict(rows=frame["rows"], pairs=len(cases), median_saved_ms_per_chain={
            k: median(x[k] for x in cases) for k in cases[0]}))
    need(len(result) == 4, "S43 sample count")
    return result


def clocks(e):
    """Per transition save the two readiness margins and original durations.

    If readiness is max(x,y), advancing x and y by a and b yields an
    advance of min(a + max(0,y-x), b + max(0,x-y)). This preserves all
    measured additive gaps and costs as in critical33.restore_path.
    """
    def margin(x, y):
        return max(0., y-x), max(0., x-y)
    def duration(k):
        x = e[k+".end"]-e[k+".start"]
        need(isfinite(x) and x >= 0., "invalid event")
        return x
    layers = []
    for layer in range(2, 6):
        pref = f"{layer}/"
        ops = []
        prev = e[pref+"begin"]
        for j in range(9):
            key = pref+("o", "mlp", "q")[j//3]+"."+str(j%3)
            wait = None
            if j >= 3:
                wait = margin(e[pref+f"wait.{j-3}.start"], ops[j-3][-1])
            side = None
            if j < 6:
                ar = pref+f"ar{1+j//3}.{j%3}"
                side = (*margin(e[key+".end"], prev), duration(ar))
                prev = e[ar+".end"]
            ops.append((duration(key), wait, side, prev))
        layers.append(ops)
    return layers


def advance(layers, mask, covered, fraction):
    """Delete eligible AR+Norm durations. Accelerate only the covered slots."""
    saved = 0.
    for ops in layers:
        main, side = 0., 0.
        joins = []
        for j, (ms, wait, row, _) in enumerate(ops):
            if wait is not None:
                main = min(main+wait[0], joins[j-3]+wait[1])
            if j in covered:
                main += fraction*ms
            if row is not None:
                side = min(main+row[0], side+row[1]) + (row[2] if j in mask else 0.)
                joins.append(side)
        saved += main
    return saved


def prepare(samples):
    result = []
    for group in samples:
        need(len(group) == 4, "incomplete rank set")
        ranks = []
        for e, full in group:
            data = clocks(e)
            need(isfinite(full) and full == e["done"] > 0
                 and abs(advance(data, (), (), 0.)) < EPS, "clock baseline")
            for f in (0., .3):
                check = c.restore_path(e, lambda name, ms, _: ms*f, 1.)
                need(abs(check-advance(data, ALL, range(9), f)) < EPS, "joint-clock reference")
            ranks.append((full, data))
        result.append((max(t for t, _ in ranks), ranks))
    need(result, "no four-layer samples")
    return result


def estimate(frames, mask, covered=(), fraction=0.):
    need(0 <= fraction <= 1 and set(mask) <= ALL and set(covered) <= set(range(9)),
         "fraction or scope")
    gains = []
    for whole, ranks in frames:
        adjusted = [full-advance(layers, mask, covered, fraction) for full, layers in ranks]
        need(len(adjusted) == 4 and 0 < min(adjusted) <= max(adjusted) <= whole+EPS,
             "impossible rank estimate")
        gains.append(whole-max(adjusted))
    return mean(gains)


def inverse(fn, target):
    need(isfinite(target) and target > 0., "invalid target")
    if fn(0.) >= target:
        return 0.
    if fn(1.) < target:
        return None
    low, high = 0., 1.
    for _ in range(30):
        mid = (low+high)*.5
        if fn(mid) < target:
            low = mid
        else:
            high = mid
    return high


def screen(samples, targets):
    frames = prepare(samples)
    upper = {key: estimate(frames, m) for key, m in
             (("front_O", O), ("front_Down", DOWN), ("front_both", FRONT), ("all", ALL))}
    need(max(upper["front_O"], upper["front_Down"]) <= upper["front_both"]+EPS
         and upper["front_both"] <= upper["all"]+EPS, "joint nesting")
    table = {}
    for label, mask, covered in (
            ("front_MLP", FRONT, (3, 4)), ("front_O_MLP", FRONT, (0, 1, 3, 4)),
            ("front_O_MLP_Q", FRONT, (0, 1, 3, 4, 6, 7)),
            ("all_MLP", ALL, (3, 4, 5)), ("all_O_MLP_Q", ALL, tuple(range(9)))):
        def gain(f):
            return estimate(frames, mask, covered, f)
        base = gain(0.)
        row = dict(saved_if_20pct_shorter_ms=gain(.2), saved_if_free_ms=gain(1.))
        for name, target in targets.items():
            fraction = inverse(gain, target)
            row[name] = dict(missing_after_joint_ms=max(0., target-base),
                             min_duration_cut_pct=None if fraction is None else 100*fraction,
                             min_effective_speed_factor=None if fraction is None or fraction == 1.
                             else 1./(1.-fraction),
                             can_reach_with_finite_speed=fraction is not None and fraction < 1.)
        table[label] = row
    return dict(windows=len(frames), mean_slowest_ms=mean(t for t, _ in frames),
                targets_ms=targets, ideal_SUM_plus_norm_saved_ms=upper, scopes=table)


def q32(stage, pin):
    anchor = r.review(stage, pin)
    doc = sealed(stage/"audit.json", pin)
    root = stage.parent.parent/doc["owner"]/"Bobs"
    traces = [r.source(root, k, doc["cycle126"][k], doc["hhk123"]["ranks"][k]) for k in range(4)]
    samples = []
    for group, row in zip(zip(*traces), anchor["frames"]):
        need(r.frame(group) == row, "S127 cycle drift")
        j = row["order"].index("H")
        samples.append([(rec["cycles"][j]["ms"], row["H"]["rank_whole_ms"][i])
                        for i, (rec, _) in enumerate(group)])
    need(len(samples) == 16, "S127 coverage")
    return samples


def q64(d):
    root = d.parent/"tw71-c64.iDbdnObf"
    doc = sealed(d/"tw71-read.ziXfSYq9/report.json", S71)
    cycle = doc["cycle"]
    need(doc["owner"] == cycle["owner"] == root.name and doc["diagnosis_exit"] == 2
         and doc["formal"] is False, "S71 scope")
    clocks64 = l.rank_clocks(root/"Bobs", doc["observed"], l.Q64, r.clock(), pins=cycle["rank_sha256"])
    samples = clocks64["samples"]
    need(len(samples) == 8 and [l._summary(x) for x in samples] == cycle["samples"],
         "S71 observed clocks")
    return [[(e, stats["whole"]) for e, stats in sample["ranks"]] for sample in samples]


def targets(wall, tail, tier):
    raw = wall[tier]
    info = tail[tier]
    count = 15*raw["B"]["counts"]["mixed_large_even"]
    need(count == info["mixed_cycles"] == {"Q32": 1020, "Q64": 4095}[tier]
         and raw["remaining_s"] == info["remaining_s"] and tail["s65_sha256"] == WALL, "S65 source")
    target = raw["required_ms_per_selected_per_15_cycles"]
    alt = info["B"]["windows"]["unbounded"]
    delta = alt["conditional_saved_s"]
    need(0 < delta < raw["remaining_s"]
         and abs(target-1000*raw["remaining_s"]/count) < EPS
         and abs(alt["required_mixed_ms_per_cycle"]-1000*(raw["remaining_s"]-delta)/count) < EPS,
         "S98 budget")
    return dict(mixed_only=target, with_hypothetical_tail_recovery=alt["required_mixed_ms_per_cycle"])


def run(d):
    need(d.is_absolute() and d.resolve(strict=True) == d, "absolute evidence directory")
    for mod in (c, l, r, s):
        path = Path(mod.__file__)
        need(sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == PINS[path.name],
             "reader revision")
    wall = sealed(d/"tw65-budget.G2ooYd9s/report.json", WALL)
    tail = sealed(d/"tw98-sense.jfdHJKb2/report.json", S98)
    return dict(S43_Q32_projection_chain=chain43(d),
                Q32_HHK_S127=screen(q32(d/"tw127-active.9L294e92", S127), targets(wall, tail, "Q32")),
                Q64_resident_S71=screen(q64(d), targets(wall, tail, "Q64")),
                assumptions=[
                    "Independent alternatives in ms. S43 is a projection chain, not a four-layer clock.",
                    "front = O/Down exchanges 0,1. Stripe 2 unchanged. all includes the ragged stripe.",
                    "S43 SUM excludes AddNorm. Full windows erase both, an optimistic communication bound.",
                    "Credit faster serial E/F pairs only for the named S43 sensitivity, never the full window.",
                    "Projection cuts are uniform on the named intervals. MLP includes activation.",
                    "A null cut is unreachable even deleting the named intervals. Recompute the slowest TP rank.",
                    "No new contention, tile costs, memory or inter-rank feedback. No extra credit for residuals.",
                    "S127 H windows are a proxy against the Q32 historical C gap. No HHK or NZ gain added.",
                    "S98 matched tail recovery is hypothetical. The original numerical rejection stands."],
                formal=False, numerical_gate_passed=False, throughput_claim=False,
                model_claim=False, new_inference=False, causal=False)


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
