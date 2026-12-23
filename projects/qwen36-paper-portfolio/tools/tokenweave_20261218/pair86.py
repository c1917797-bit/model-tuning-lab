"""S86. CPU-only dual HCCL group screen using the sealed S43 four-rank clocks.

PYTHONPATH="$D/tw76-split.aLxYNWPd" python3 -B pair86.py \
  "$(dirname "$D")/tw43-c1.NoiAPGH6" "$D/tw43-check.ZkyfGGwb/audit.json"
"""
from hashlib import sha256
from importlib.util import find_spec
import json
from math import isfinite
from pathlib import Path
from statistics import median, mean
import sys
from types import ModuleType


PIN = "80d1e262b0d59412ef1a6dd92ef327ac99bcb9dc9a46274b02e17b2d1a728d50"
MODES = ("fixed", "proportional", "upper")


def need(ok, reason):
    if not ok:
        raise ValueError("S86 " + reason)


def parent():
    spec = find_spec("split76")
    need(spec and spec.origin, "split76 missing")
    path = Path(spec.origin)
    need(path.name == "split76.py" and path.is_file() and not path.is_symlink(), "S76 file")
    src = path.read_bytes().replace(b"\r\n", b"\n")
    need(sha256(src).hexdigest() == PIN, "S76 reader drift")
    mod = ModuleType("split76_pinned")
    mod.__file__ = str(path)
    exec(compile(src, mod.__file__, "exec"), vars(mod))
    return mod


s = parent()
c = s.c
TOL = s.TOL


def union(window, ranges):
    """Measure the clipped union, never the sum of two concurrent transfers."""
    lo, hi = window
    need(0 <= lo < hi and isfinite(hi), "gate window")
    cursor, total = lo, 0.
    for a, b in sorted(ranges):
        need(0 <= a < b and isfinite(b), "SUM interval")
        total += max(0., min(b, hi) - max(a, cursor))
        cursor = max(cursor, b)
    need(0 <= total <= hi-lo+TOL, "overlap accounting")
    return total


def replay(e, gain=0.):
    """Only O2 SUM changes queue. Keep S76's measured stream and wait gaps."""
    starts, ends = {}, {}
    main = old_main = norm = old_norm = 0.
    need(0 <= gain < s.duration(e, ("main", 0)), "Gate0 saving")

    def issue(tag, i, start):
        key = tag, i
        size = s.duration(e, key) - (gain if key == ("main", 0) else 0.)
        need(isfinite(start) and start >= 0 and isfinite(size) and size > 0, "task")
        starts[key] = start
        ends[key] = start + size
        return ends[key]

    def gap(value):
        need(value >= -c.EPS-1e-10, "readiness violation")
        return max(0., value)

    def compute(tag, i):
        nonlocal main, old_main
        a, b = e[tag][i]
        main = issue(tag, i, main + gap(a-old_main))
        old_main = b

    def send(i):
        nonlocal norm, old_norm
        a, _, d = e["comm"][i]
        residual = gap(a-max(old_main, old_norm))
        if i == 2:
            # Give O2 its own group immediately after O0 Norm and O2.
            # Carry its original dispatch gap on this lane before the join.
            stop = issue("sum", i, max(main, ends["norm", 0]))
            ready = max(stop + residual, norm)
        else:
            ready = issue("sum", i, max(main, norm) + residual)
        norm = issue("norm", i, ready)
        old_norm = d

    def wait(i):
        nonlocal main, old_main
        a, b = e["waits"][i]
        ready = main + gap(a-old_main)
        main = max(ready, ends["norm", i]) + gap(b-max(a, e["comm"][i][2]))
        old_main = b

    for i in range(3):
        compute("o", i)
        send(i)
    for i in range(3):
        wait(i)
        for k in range(3):
            compute("main", 3*i+k)
        send(3+i)
    for i in range(3):
        wait(3+i)
        compute("q", i)
    done = main + gap(e["done"]-old_main)
    need(len(ends) == 27 and norm <= done+TOL, "unfinished call")
    return done, starts, ends


def exposure(clock):
    _, a, b = clock
    return union((a["main", 0], b["main", 0]),
                 [(a["sum", i], b["sum", i]) for i in range(6)])


def evaluate(e, f):
    # F is used solely to cap the possible reduction in Gate0 duration.
    old = s.replay(e, split=False)
    fixed = replay(e)
    _, a, b = fixed
    before, after = exposure(old), exposure(fixed)
    need(abs(old[1]["main", 0]-a["main", 0]) < TOL, "Gate0 moved")
    removed = max(0., before-after)
    excess = max(0., s.duration(e, ("main", 0))-s.duration(f, ("main", 0)))
    prop = min(excess, before)*removed/before if before else 0.
    high = min(excess, removed)
    need(-TOL <= prop <= high+TOL, "excess accounting")
    done = (fixed[0], replay(e, prop)[0], replay(e, high)[0])
    need(done[2] <= done[1]+TOL and done[1] <= done[0]+TOL and done[0] <= old[0]+TOL,
         "nonmonotone projected time")
    savings = {mode: max(0., old[0]-t) for mode, t in zip(MODES, done)}
    shared = max(0., min(b["sum", 1], b["sum", 2])-max(a["sum", 1], a["sum", 2]))
    obs = dict(gate0_union_before_ms=before, gate0_union_after_ms=after,
               gate0_union_removed_ms=removed, gate0_excess_ms=excess,
               gate0_proportional_ms=prop, gate0_upper_ms=high,
               simultaneous_o1_o2_ms=shared, o2_start_advance_ms=old[1]["sum", 2]-a["sum", 2])
    return savings, obs


def paired(values):
    need(len(values) == 4, "four ranks")
    calls = [[evaluate(e, f) for e, f in zip(r["E"]["timeline"], r["F"]["timeline"])]
             for r in values]
    need(all(len(v) == 6 for v in calls), "six calls")
    output = {}
    for mode in MODES:
        gains = [sum(v[0][mode] for v in rank)/6 for rank in calls]
        result = dict(rank_ms=gains)
        for clock, field in s.CLOCKS.items():
            before = [v["E"][field]/6 for v in values]
            after = [x-y for x, y in zip(before, gains)]
            need(all(isfinite(x) and x > 0 for x in before+after), "burst duration")
            result[clock] = dict(before_ms=max(before), after_ms=max(after),
                                 slow_before=before.index(max(before)), slow_after=after.index(max(after)),
                                 saving_ms=max(before)-max(after))
        output[mode] = result
    return output, [v[1] for rank in calls for v in rank]


def frame(records, prior):
    orders = prior["source_orders"]
    need(len(records) == 4 and len(orders) == 12, "frame coverage")
    pairs, obs = [], []
    for i, order in enumerate(orders, 2):
        sample = [r["samples"][i] for r in records]
        need(all("".join(v["order"]) == order for v in sample), "order drift")
        pair, calls = paired([v["values"] for v in sample])
        pairs.append(pair)
        obs.extend(calls)
    need(len(obs) == prior["timed_rank_calls"] == 288, "sample coverage")
    stats = {k: dict(mean=mean(v[k] for v in obs), median=median(v[k] for v in obs))
             for k in obs[0]}
    return dict(step=prior["step"], layer=prior["layer"], rows=prior["rows"], pieces=prior["pieces"],
                timed_rank_calls=len(obs), exposure=stats, source_orders=orders,
                modes={k: s.summarize([p[k] for p in pairs], orders) for k in MODES})


def run(owner, audit):
    # Full S76 run includes S67 and S43 validation of source, clocks, exits,
    # rank identity, geometry, event dependencies, all 12 pairs and E/F order.
    verified = s.run(owner, audit)
    lib = c.helper(audit.parent)
    records = [lib.read(owner/"results"/f"rank-{i}.json", pin)["frames"][4:]
               for i, pin in enumerate(verified["rank_sha256"])]
    frames = [frame(rows, prior) for rows, prior in zip(zip(*records), verified["frames"])]
    result = {k: verified[k] for k in ("owner", "plan", "audit_sha256", "rank_sha256",
              "comm67_sha256", "sensitivity43_sha256", "minimum_ms")}
    return dict(result, source=sha256(Path(__file__).read_bytes()).hexdigest(), split76_sha256=PIN,
                frames=frames, summary={k: s.overall(frames, k) for k in MODES},
                projected_only=True, formal=False, model_claim=False, numerical_gate_passed=False,
                eligible_for_holdout=False, peak_gate_proven=False, q64_measured=False,
                limitations=[
                    "Q32 S43 projection chain only. No new clocks, service or device operations.",
                    "Only O2 SUM gets its own group. Norm2 of O2 waits on O1 norm and its SUM.",
                    "Fixed uses original E durations. Preserve dispatch gaps and both consumer waits.",
                    "Use unshortened Gate0 to measure removed SUM union once. Never shorten other nodes.",
                    "Proportional restores capped E-F excess in proportion to lost SUM exposure.",
                    "Upper restores at most the lost time and positive Gate0 E-F excess.",
                    "No shared-link slowdown, peer feedback, extra events, or second group memory modeled.",
                    "Re-select the slow rank per six-call burst. Wall proxy retains E overhead."])


if __name__ == "__main__":
    need(len(sys.argv) == 3, "expected owner and audit")
    print(json.dumps(run(Path(sys.argv[1]), Path(sys.argv[2])), sort_keys=True, allow_nan=False))
