"""S70. Conditional projection and attention/GDN budget on sealed C clocks.

From D/tw19wd use PYTHONPATH="$D/tw19wd:$F:$D/tw66-lead.emgaNn6f"
and python3 -B "$J/joint70.py" "$D". No accelerator or service access.
F is the maintainer tools directory, J contains the new reader.

Each rank uses its own four-layer cycle, both streams and all six barriers
per transition. Rates are effective dense TFLOP/s per rank, not hardware
peaks. No result admits performance, numerical equivalence or deployment.
"""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean
import sys

import critical33 as c
from critical33 import check, read
import pipeline38 as p
from tri21_flow import width
import wall65


WALL = "7e3b24bfbaf5b237caac872d855b4c09ec23c4dec3c48d2ca8daf6d8b7cd09a2"
RATES = (0., 180., 183.7, 200., 220.)
COMM = (0., .20, .30)
CORES = {"both": ("attention", "gdn"), "attention": ("attention",),
         "gdn": ("gdn",), "fia_fla": ("fia", "fla")}
TOL = 1e-7


def work(n):
    """GFLOP per dense call. Order mirrors critical33.restore_path.

    tw_inputs.shapes: O=1536x5120, GateUp=5120x8704, Down=4352x5120.
    One QKV=5120x3584 and three QKVZ=5120x4096 in O2..O6.
    The MLP duration includes SwiGLU. Only its two GEMMs count as work.
    """
    check(type(n) is int and 7168 <= n <= 8064 and n % 2 == 0, "row geometry")
    k = width(n)
    check(k == ((n+576)//1152)*384 and 0 < 2*k < n, "three-piece width")
    tasks = []
    for layer in range(2, 6):
        dim = 3584 if (layer+1) % 4 == 3 else 4096
        for op, channels in (("o", 1536), ("mlp", 8704+4352), ("q", dim)):
            for j, rows in enumerate((k, k, n-2*k)):
                tasks.append((f"{op}.{j}", 2*rows*5120*channels/1e9))
    expected = 2*n*5120*(4*(1536+8704+4352)+3584+3*4096)/1e9
    check(abs(sum(v for _, v in tasks)-expected) < TOL, "logical work")
    return tasks


def path(events, tasks, rate, comm):
    """Hold faster nodes at their original durations. None removes all GEMMs
    and the entire MLP interval, including activation, as a limiting case.
    """
    check(rate is None or (type(rate) in (float, int) and isfinite(rate) and rate >= 0),
          "invalid effective rate")
    check(0 <= comm <= 1 and len(tasks) == 36, "communication or call count")
    used = 0

    def shorten(op, ms, _):
        nonlocal used
        name, gflop = tasks[used]
        used += 1
        check(name == op and ms > 0 and gflop > 0, "projection order or geometry")
        if rate is None:
            return ms
        return max(0., ms-gflop/rate) if rate else 0.

    saving = c.restore_path(events, shorten, comm)
    check(used == len(tasks) and saving >= -TOL, "incomplete projection path")
    return max(0., saving)


def project(samples, rate, comm):
    """List of four-rank alternative durations, retaining nested core costs."""
    result = []
    for sample in samples:
        ranks = sample["ranks"]
        check(len(ranks) == 4, "four clocks required")
        frame = []
        for e, m in ranks:
            core = {k: sum(m[v] for v in group) for k, group in CORES.items()}
            check(0 < m["fia"] <= m["attention"]+1e-5 and
                  0 < m["fla"] <= m["gdn"]+1e-5, "invalid nested core duration")
            left = m["whole"] - path(e, sample["tasks"], rate, comm)
            check(isfinite(left) and left >= core["both"]-TOL, "invalid critical path")
            frame.append((left, core))
        result.append((max(m["whole"] for _, m in ranks), frame))
    check(result, "empty tier")
    return result


def estimate(projection, field="both", fraction=0.):
    """Mean saving after selecting one slowest rank per whole cycle."""
    check(field in CORES and 0 <= fraction <= 1, "invalid core intervention")
    values = []
    for whole, ranks in projection:
        check(len(ranks) == 4, "incomplete projection")
        after = [left-fraction*core[field] for left, core in ranks]
        check(min(after) >= -TOL and max(after) <= whole+TOL, "invalid adjusted clock")
        values.append(whole-max(after))
    return mean(values)


def minimum(fn, target, high):
    """Increasing conditional saving. None means unreachable in this range."""
    check(isfinite(target) and target > 0 and isfinite(high) and high > 0, "invalid target")
    if fn(0.) >= target:
        return 0.
    if fn(high) < target:
        return None
    low = 0.
    for _ in range(32):
        mid = (low+high)*.5
        if fn(mid) < target:
            low = mid
        else:
            high = mid
    return high


def scenario(projection, target):
    base = estimate(projection)
    required = {key: minimum(lambda f: estimate(projection, key, f), target, 1.)
                for key in CORES}
    return dict(projected_saving_ms=base, need_more_ms=max(0., target-base),
                reaches_without_core_change=base >= target,
                required_core_pct={k: None if v is None else v*100 for k, v in required.items()})


def frontier(samples, comm, targets):
    """Each rate is an independent counterfactual, relative to the same C."""
    choices = {str(rate): project(samples, rate, comm) for rate in RATES}
    choices["zero_duration"] = project(samples, None, comm)
    deltas = [estimate(x) for x in choices.values()]
    check(all(a <= b+TOL for a, b in zip(deltas, deltas[1:])), "nonmonotone rate frontier")
    if not comm:
        check(abs(deltas[0]) < TOL, "identity intervention")
    result = {}
    for key, target in targets.items():
        feasible = deltas[-1] >= target
        threshold = (minimum(lambda x: estimate(project(samples, x, comm)), target, 1000.)
                     if feasible else None)
        result[key] = dict(target_ms=target, projection_and_comm_can_cover=feasible,
                           min_rate_up_to_1000_tflops=threshold,
                           cases={k: scenario(v, target) for k, v in choices.items()})
    return result


def inputs(d, tier):
    # Reuse S38 verification including the original S33 / S35 numerator,
    # rank clock, sample order, owner, episode and pin checks.
    rows, prior = p.samples(d, tier)
    short = tier == "Q32"
    name, pin = (("tw29-cyclec32-audit.json", p.AUDIT32) if short else
                 ("tw29-cyclec35-recovered.json", p.AUDIT64))
    report = json.loads(read(d/"tw19wd"/name, pin))
    info = (report["extra"] if short else report)["probe"]
    check(prior["audit"] == pin and prior["owner"] == report["owner"] and
          len(rows) == len(info["samples"]) == (4 if short else 8), "trace coverage")
    root = d.parent/prior["owner"]/"Bobs"/"q38_overlap29"
    logs = [json.loads(read(root/f"rank-{i}.json", h)) for i, h in enumerate(info["rank_sha256"])]
    check(len(logs) == 4 and all(rec["rank"] == i and rec["physical"] == i+2
          and len(rec["frames"]) == len(rows) for i, rec in enumerate(logs)), "rank inventory")
    clock = c.cycle32.summarize if short else p.b.z.readers()[1]
    samples = []
    for j, row in enumerate(rows):
        ranks = []
        for rec in logs:
            frame = rec["frames"][j]
            check(frame["index"] == row["eligible"] and frame["n"] == row["rows"], "sample identity")
            e = frame["ms"]
            stats = clock(e)
            check(abs(sum(stats[k] for k in c.PARTITION)-stats["whole"]) < .005,
                  "nonoverlapping cycle partition")
            ranks.append((e, stats))
        r = max(range(4), key=lambda rank: ranks[rank][1]["whole"])
        check(r+2 == row["physical"] and ranks[r][1] == info["samples"][j]["slow_rank_ms"]
              and abs(ranks[r][1]["whole"]-row["whole_ms"]) < TOL, "slow rank drift")
        samples.append(dict(n=row["rows"], step=row["eligible"], ranks=ranks,
                            slow=r, tasks=work(row["rows"])))
    # Check the independent historical uniform 30% intervention as well.
    delta = mean(max(m["whole"] for _, m in s["ranks"]) -
                 max(m["whole"]-c.restore_path(e, lambda _, ms, ref: .3*ms, .3)
                     for e, m in s["ranks"]) for s in samples)
    check(abs(delta-prior["scenarios_ms"]["30"]["projection_and_communication"]) < TOL,
          "S35 reference drift")
    return samples, prior


def screen(d, tier, budget):
    samples, prior = inputs(d, tier)
    counts = budget["B"]["counts"]["mixed_large_even"]
    target = budget["required_ms_per_selected_per_15_cycles"]
    check(counts == (68 if tier == "Q32" else 273) and prior["cycles_per_step"] == 15
          and abs(target-budget["remaining_s"]*1000/(15*counts)) < TOL, "S65 goal")
    goals = {"current": target}
    if tier == "Q64":
        # Old C and new S38 are different baselines. Do not credit the S38
        # gain twice by claiming an old replay directly measures S38.
        goals["historical_C"] = prior["required_ms"]
    critical = [s["ranks"][s["slow"]][1] for s in samples]
    metrics = {k: mean(x[k] for x in critical)
               for k in ("whole", "o", "mlp", "q", "attention", "gdn", "fia", "fla", "wait_sum")}
    return dict(owner=prior["owner"], audit=prior["audit"], samples=len(samples),
                sample_geometry=[[s["step"], s["n"], s["slow"]+2] for s in samples],
                selected_steps=counts, historical_steps=prior["historical_steps"],
                remaining_s=budget["remaining_s"], metrics_ms=metrics,
                mean_logical_gflop_per_rank=mean(sum(v for _, v in s["tasks"]) for s in samples),
                by_comm_reduction_pct={str(round(100*u)): frontier(samples, u, goals) for u in COMM})


def run(d):
    budget = wall65.read(d)
    checked = json.loads(read(d/"tw65-budget.G2ooYd9s"/"report.json", WALL))
    check(budget == checked, "S65 wall report mismatch")
    return dict(tiers={key: screen(d, key, budget[key]) for key in ("Q32", "Q64")},
                source=sha256(Path(__file__).read_bytes()).hexdigest(), wall_report=WALL,
                formal=False, new_device_run=False, numerical_gate_passed=False,
                model_claim=False, measured_s38_cycle=False,
                assumptions=[
                    "C measured cycles only. Q64 current target uses S53 wall gaps with pre-S38 C clocks.",
                    "Q64 historical_C is a separate old-C stress test. Do not add S38 savings.",
                    "Rates in dense TFLOP/s per rank. 0.0 keeps original compute. 183.7 is one Down reference.",
                    "Use min(measured time, GFLOP/rate) for each O, MLP including SwiGLU, and QKV(Z).",
                    "zero_duration removes even SwiGLU. Rates are hypothetical, not peak specifications.",
                    "SUM+AddNorm durations shrink uniformly by the indicated percent. Keep order and waits.",
                    "Each core field is an independent equal percentage of that field on all ranks and steps.",
                    "both scales Attention and GDN, fia_fla only their nested kernels. BA and merges fixed.",
                    "No new contention, cross-rank timing feedback, memory or numerical prediction.",
                    "Mean per-cycle savings select the slowest rank per sample. No wall gain inferred.",
                    "Null is unreachable within the stated range. No candidate selected by an output value."])


if __name__ == "__main__":
    check(len(sys.argv) == 2, "expected D")
    print(json.dumps(run(Path(sys.argv[1]).resolve(strict=True)), sort_keys=True, allow_nan=False))
