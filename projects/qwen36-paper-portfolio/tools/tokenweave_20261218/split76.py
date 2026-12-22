"""S76. CPU-only dependency replay on sealed S43 four-rank E/F observations.

python3 -B split76.py "$(dirname "$D")/tw43-c1.NoiAPGH6" "$D/tw43-check.ZkyfGGwb/audit.json"

Keep the ALT AddNorm stream, give SUM a separate ordered queue. This is
a timing screen for mixed Q32 projections. No NPU, new measurement,
operator replacement, service admission or memory claim.
"""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median
from types import ModuleType


def need(ok, msg):
    if not ok:
        raise ValueError("S76 " + msg)


PARENT = "830ed328e6abbb0c4999c6bcacf4ff9c3f46b1f67e4cbdd70260f79a785d4d87"


def parent():
    path = Path(__file__).with_name("comm67.py")
    need(path.is_file() and not path.is_symlink(), "S67 reader")
    body = path.read_bytes().replace(b"\r\n", b"\n")
    need(sha256(body).hexdigest() == PARENT, "S67 drift")
    mod = ModuleType("comm67")
    mod.__file__ = str(path)
    exec(compile(body, str(path), "exec"), vars(mod))
    return mod


c = parent()
CLOCKS = {"device": "burst_ms", "wall_proxy": "wall_ms"}
# The third comparison isolates splitting from the independent assumption
# of attaining all faster F durations, with a new slow rank on both sides.
MODES = {"fixed": ("base", "split"), "optimistic": ("base", "fast_split"),
         "fast_no_split": ("base", "fast"), "optimistic_increment": ("fast", "fast_split")}
TOL = 1e-8


def validate(lib, row, serial):
    """S43 immediate waits on F, common consumer waits and MLP event pairs."""
    need(set(row) == {"o", "main", "q", "ops", "comm", "waits", "extra", "done"},
         "timeline schema")
    lib.nodes(row)
    need(len(row["ops"]) == 9 and all(type(t) in (float, int) and t > 0 and
         abs(b-a-t) <= c.EPS for t, (a, b) in zip(row["ops"], row["main"])),
         "MLP duration")
    extra = row["extra"]
    waits = row["waits"]
    need(len(waits) == 6 and len(extra) == (6 if serial else 0)
         and all(len(w) == 2 for w in waits+extra), "wait count")
    intervals = []
    for i, t in enumerate(row["o"]):
        intervals.append(t)
        if serial:
            intervals.append(extra[i])
    for i in range(3):
        intervals.extend([waits[i], *row["main"][3*i:3*i+3]])
        if serial:
            intervals.append(extra[i+3])
    for i in range(3):
        intervals.extend([waits[i+3], row["q"][i]])
    ticks = [v for part in intervals for v in part]+[row["done"]]
    need(all(type(v) in (int, float) and isfinite(v) and 0 <= v < 5000 for v in ticks)
         and all(a <= b+c.EPS for a, b in zip(ticks, ticks[1:])), "wait order")
    for i, (a, b, d) in enumerate(row["comm"]):
        need(a < b < d <= waits[i][1]+c.EPS and
             (not serial or d <= extra[i][1]+c.EPS), "SUM/Norm dependency")


def duration(row, key):
    tag, i = key
    if tag in ("sum", "norm"):
        x, y, z = row["comm"][i]
        return y-x if tag == "sum" else z-y
    x, y = row[tag][i]
    return y-x


def replay(e, f=None, *, split=True):
    """Propagate E's post-readiness gaps, including the consumer wait edges.

    Only SUM_i loses the dependency on Norm_(i-1). It still waits for
    SUM_(i-1) and its own producer. Norm_i needs both SUM_i and Norm_(i-1).
    If f is supplied, use the smaller observed duration at each node.
    E residuals stay fixed. New stream bookkeeping costs are unknown.
    """
    starts, ends = {}, {}
    main = old_main = 0.
    sum_end = norm_end = old_norm = 0.

    def gap(value):
        need(value >= -c.EPS-1e-10, "readiness violation")
        # Never backdate a node. Use the same nonnegative residual in
        # control and treatment. Report any clock correction separately.
        return max(0., value)

    def issue(tag, i, start):
        key = tag, i
        size = duration(e, key)
        if f is not None:
            size = min(size, duration(f, key))
        need(isfinite(start) and start >= 0 and isfinite(size) and size > 0, "task")
        starts[key] = start
        ends[key] = start+size
        return ends[key]

    def compute(tag, i):
        nonlocal main, old_main
        a, b = e[tag][i]
        main = issue(tag, i, main+gap(a-old_main))
        old_main = b

    def send(i):
        nonlocal sum_end, norm_end, old_norm
        a, _, d = e["comm"][i]
        # The old stream was ordered through the preceding AddNorm.
        residual = gap(a-max(old_main, old_norm))
        ready = max(main, sum_end if split else norm_end)
        sum_end = issue("sum", i, ready+residual)
        norm_end = issue("norm", i, max(sum_end, norm_end))
        old_norm = d

    def wait(i):
        nonlocal main, old_main
        a, b = e["waits"][i]
        ready = main+gap(a-old_main)
        main = max(ready, ends["norm", i])+gap(b-max(a, e["comm"][i][2]))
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
    done = main+gap(e["done"]-old_main)
    need(len(ends) == 27 and norm_end <= done+TOL, "unfinished call")
    return done, starts, ends


def evaluate(lib, e, f):
    validate(lib, e, False)
    validate(lib, f, True)
    # Includes C/E worker contract, F serialization and clock overlap checks
    # for E and F. The full signed inventory is checked separately by run().
    c.evaluate(lib, e, f)
    baseline = replay(e, split=False)[0]
    split = replay(e)[0]
    fast = replay(e, f, split=False)[0]
    fast_split = replay(e, f)[0]
    adjustment = baseline-e["done"]
    need(-TOL <= adjustment <= 40*c.EPS+TOL, "control reconstruction")
    need(fast_split <= min(split, fast)+TOL and max(split, fast) <= baseline+TOL,
         "nonmonotone simulation")
    return dict(base=0., split=max(0., baseline-split), fast=max(0., baseline-fast),
                fast_split=max(0., baseline-fast_split), correction_ms=abs(adjustment))


def paired(lib, values):
    lib.one_sample(values)
    calls = [[evaluate(lib, e, f) for e, f in zip(r["E"]["timeline"], r["F"]["timeline"])]
             for r in values]
    need(len(calls) == 4 and all(len(rank) == 6 for rank in calls), "four ranks x six calls")
    output = {}
    for mode, (a, b) in MODES.items():
        result = {}
        for clock, field in CLOCKS.items():
            def times(policy):
                # Preserve all between-call gaps and the E burst residual.
                return [(v["E"][field]-sum(x[policy] for x in rank))/6
                        for v, rank in zip(values, calls)]
            before, after = times(a), times(b)
            need(all(isfinite(x) and x > 0 for x in before+after), "nonphysical burst")
            result[clock] = dict(before_ms=max(before), after_ms=max(after),
                                 slow_before=before.index(max(before)), slow_after=after.index(max(after)),
                                 saving_ms=max(before)-max(after))
            if clock == "device":
                result["rank_ms"] = [x-y for x, y in zip(before, after)]
        output[mode] = result
    for clk in CLOCKS:
        need(abs(output["optimistic"][clk]["saving_ms"]-
                 output["fast_no_split"][clk]["saving_ms"]-
                 output["optimistic_increment"][clk]["saving_ms"]) < TOL,
             "increment decomposition")
    return output, max(x["correction_ms"] for rank in calls for x in rank)


def stats(samples, orders):
    v = c.summarize(samples, orders)
    return dict(v, mean_ms=mean(samples), reaches_floor=v["median_ms"] >= c.FLOOR)


def summarize(pairs, orders):
    out = {}
    for key in CLOCKS:
        items = [p[key] for p in pairs]
        values = [i["saving_ms"] for i in items]
        out[key] = dict(stats(values, orders), paired_ms=values,
                        before_mean_ms=mean(x["before_ms"] for x in items),
                        after_mean_ms=mean(x["after_ms"] for x in items),
                        slow_rank_before=[x["slow_before"] for x in items],
                        slow_rank_after=[x["slow_after"] for x in items])
    out["ranks"] = [dict(rank=r, physical=r+2,
                         **stats([p["rank_ms"][r] for p in pairs], orders)) for r in range(4)]
    out["reaches_both_floors"] = all(out[k]["reaches_floor"] for k in CLOCKS)
    out["clears_time_proxy"] = all(out[k]["clears_proxy"] for k in CLOCKS)
    return out


def frame(lib, records, geom):
    step, layer, n = geom
    k = (n+576)//1152*384
    parts = [k, k, n-2*k]
    need(len(records) == 4 and all((r["step"], r["layer"], r["rows"]) == geom
         and r["layout"]["pieces"] == parts and r["complete"] is True
         and r["phase"] == "paired" and len(r["samples"]) == 14 for r in records),
         "frame geometry")
    orders, pairs, errors = [], [], []
    for i in range(2, 14):
        order = lib.ORDERS[(i-2) % 4]
        need(all("".join(r["samples"][i]["order"]) == order for r in records), "order drift")
        pair, err = paired(lib, [r["samples"][i]["values"] for r in records])
        pairs.append(pair)
        orders.append(order)
        errors.append(err)
    return dict(step=step, layer=layer, rows=n, pieces=parts, timed_rank_calls=288,
                max_control_clock_correction_ms=max(errors), source_orders=orders,
                modes={k: summarize([p[k] for p in pairs], orders) for k in MODES})


def overall(frames, mode):
    need(len(frames) == 4, "incomplete frames")
    v = [x["modes"][mode] for x in frames]
    result = {}
    for clk in CLOCKS:
        result[clk] = dict(mean_ms=mean(x[clk]["mean_ms"] for x in v),
                           mean_frame_median_ms=mean(x[clk]["median_ms"] for x in v),
                           minimum_frame_median_ms=min(x[clk]["median_ms"] for x in v))
    result["ranks"] = [dict(rank=i, physical=i+2, mean_ms=mean(x["ranks"][i]["mean_ms"] for x in v),
                            mean_frame_median_ms=mean(x["ranks"][i]["median_ms"] for x in v))
                       for i in range(4)]
    result["frames_reaching_both_floors"] = sum(x["reaches_both_floors"] for x in v)
    result["frames_clearing_time_proxy"] = sum(x["clears_time_proxy"] for x in v)
    result["all_frames_time_proxy"] = all(x["clears_time_proxy"] for x in v)
    return result


def run(owner, audit):
    need(not (owner/"exit_code").is_symlink() and (owner/"exit_code").is_file(), "owner exit")
    proof = c.run(owner, audit)
    lib = c.helper(audit.parent)
    need(proof["owner"] == c.OWNER and proof["audit_sha256"] == c.AUDIT and
         proof["plan"] == c.PLAN and proof["helper_sha256"] == c.HELPER and
         len(proof["rank_sha256"]) == len(set(proof["rank_sha256"])) == 4, "S67 proof")
    records = []
    for rank, pin in enumerate(proof["rank_sha256"]):
        rec = lib.read(owner/"results"/f"rank-{rank}.json", pin)
        need(rec["rank"] == rank and rec["physical"] == rank+2 and len(rec["frames"]) == 8,
             "wrong rank")
        records.append(rec["frames"][4:])
    frames = [frame(lib, batch, geom) for batch, geom in zip(zip(*records), c.FRAMES)]
    return dict(owner=c.OWNER, plan=c.PLAN, audit_sha256=c.AUDIT,
                rank_sha256=proof["rank_sha256"], source=sha256(Path(__file__).read_bytes()).hexdigest(),
                comm67_sha256=PARENT, sensitivity43_sha256=c.HELPER,
                frames=frames, minimum_ms=c.FLOOR, summary={k: overall(frames, k) for k in MODES},
                projected_only=True, formal=False, model_claim=False, numerical_gate_passed=False,
                eligible_for_holdout=False, peak_gate_proven=False, q64_measured=False,
                limitations=[
                    "Each projection chain ends after Q. No BA, attention, GDN or service measurements.",
                    "fixed keeps E durations. optimistic uses min(E,F) for each compute, SUM and Norm.",
                    "fast_no_split uses the same min durations on the old graph.",
                    "optimistic_increment isolates the split at these same assumed durations.",
                    "Optimistic durations need not coexist. The projections are not physical bounds.",
                    "Readiness residuals below zero within S43 tolerance are clipped on both graphs.",
                    "No peer feedback, additional event cost, stream contention or memory change modeled.",
                    "Per-rank savings precede maxima. Each clock reselects the slow rank after six calls.",
                    "Wall proxy holds E overhead fixed. Source orders are not independent new paired trials."])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("owner", type=Path)
    cli.add_argument("audit", type=Path)
    args = cli.parse_args()
    print(json.dumps(run(args.owner, args.audit), sort_keys=True, allow_nan=False))
