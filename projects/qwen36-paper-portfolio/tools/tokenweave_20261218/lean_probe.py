"""On-host attribution of TokenWeave projection-chain allocator peaks and time.

Use the same frozen TP4 bootstrap and service capture as the FFN replay.
Only the three outputs consumed by the next stage are measured for lean arms.
"""
import argparse
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(Path(os.getenv("Q38_FFN_LIB", HERE.parent / "reformer_20261218")).resolve()))
import ffn_replay as runner
import tw_stream
import tw_lean
from audit_tw import check, identity, read, sha

ARMS = ("native", "weave", "select", "copy")
N = runner.WARM + runner.PAIRS
reference_plan = runner.plan


def sequence(i):
    return [ARMS[(i+j) % 4] for j in (0, 1, 3, 2)]


def plan(root, rank=None):
    original, frames = reference_plan(root, rank)
    check(original["plan_sha"] == "8331460ac2dc1a241ab1abb1256a259aae3a367e2faf6865588d8bc0db8ee04b",
          "unexpected capture")
    pins = dict(original["sources"])
    pins.update({name: sha(HERE / name) for name in ("lean_probe.py", "lean_owner.sh", "tw_lean.py")})
    cfg = dict(sources=pins, plan_sha=original["plan_sha"], arms=list(ARMS),
               warm=runner.WARM, pairs=runner.PAIRS, fields=list(runner.OUTPUTS))
    cfg["pin"] = identity(cfg)
    return cfg, frames


def test_frame(t, dist, d, stream, norm):
    n = len(d["x"])
    k = ((n + 23) // 24) * 12
    order = tw_stream.indices(t, d["x"].device, n, k)

    def ar(y):
        dist.all_reduce(y)
        return y

    def execute(arm):
        if arm == "native":
            return tw_stream.compute(t, d, ar, norm)
        module = tw_stream if arm == "weave" else tw_lean
        if module is tw_lean:
            tw_lean.RESTORE = arm
        return module.compute(t, d, ar, norm, order, k, stream)

    result = dict(cut=k, trace={}, samples=[])
    for i in range(N):
        row = dict(order=sequence(i), values={})
        result["samples"].append(row)
        for arm in row["order"]:
            dist.barrier()
            t.npu.synchronize()
            t.npu.reset_peak_memory_stats()
            base = t.npu.memory_allocated()
            start = t.npu.Event(enable_timing=True)
            end = t.npu.Event(enable_timing=True)
            start.record()
            out = execute(arm)
            end.record()
            end.synchronize()
            peak = t.npu.max_memory_allocated() - base
            ms = start.elapsed_time(end)
            bad = runner.failed(t, out, d, runner.OUTPUTS)
            del out
            row["values"][arm] = dict(ms=ms, base=base, peak=peak, failed=bad)
            flag = t.tensor([int(not bad)], dtype=t.int32, device=d["x"].device)
            if int(ar(flag).item()) != 4:
                result["trace"][arm] = bad
                return result
    result["complete"] = True
    return result


def summarize(geometry, workers):
    step, layer, n = geometry
    check(len(workers) == 4, "incomplete ranks")
    for w in workers:
        check((w["step"], w["layer"], w["rows"]) == geometry
              and w["cut"] == ((n+23)//24)*12 and w.get("complete") is True
              and w["trace"] == {} and len(w["samples"]) == N, "rank geometry or numerics")
    times = {arm: [] for arm in ARMS}
    peaks = {arm: [] for arm in ARMS}
    for i, rows in enumerate(zip(*(w["samples"] for w in workers))):
        for row in rows:
            check(row["order"] == sequence(i) and set(row["values"]) == set(ARMS), "arm order")
        for arm in ARMS:
            samples = [row["values"][arm] for row in rows]
            for x in samples:
                check(x["failed"] == [] and type(x["peak"]) is int and x["peak"] > 0
                      and type(x["base"]) is int and x["base"] > 0
                      and isfinite(x["ms"]) and x["ms"] > 0, "missing or failed sample")
            if i >= runner.WARM:
                times[arm].append(max(x["ms"] for x in samples))
                peaks[arm].append(max(x["peak"] for x in samples))
    result = {}
    for a in ARMS:
        saved = [x-y for x, y in zip(times["weave"], times[a])]
        result[a] = dict(peak_bytes=max(peaks[a]), median_ms=median(times[a]),
                         paired_ms_saved=median(saved), wins=sum(v > 0 for v in saved),
                         peak_bytes_saved=max(peaks["weave"])-max(peaks[a]))
    return dict(step=step, layer=layer, rows=n, arms=result)


def audit(root, out):
    cfg, _ = plan(root)
    check(read(out.parent / "exit_code") == 0, "owner exit")
    runner.tw_inputs.private(out)
    paths = [out / f"rank-{i}.json" for i in range(4)]
    check(set(out.iterdir()) == set(paths) and all(not p.is_symlink() for p in paths),
          "unexpected output files")
    reports = [read(p) for p in paths]
    for i, r in enumerate(reports):
        check((r["rank"], r["physical"]) == (i, i+2) and r["config"] == cfg
              and len(r["frames"]) == len(runner.FRAMES), "rank or source mismatch")
    rows = [summarize(g, [r["frames"][i] for r in reports]) for i, g in enumerate(runner.FRAMES)]
    return dict(config=cfg, ranks_sha256=[sha(p) for p in paths], frames=rows,
                exact_output_checks=len(rows)*4*N*len(ARMS)*len(runner.OUTPUTS), model_claim=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("results", type=Path, nargs="?")
    p.add_argument("--out", type=Path)
    p.add_argument("--pin")
    a = p.parse_args()
    if a.out is None and a.pin is None:
        obj = plan(a.candidate)[0] if a.results is None else audit(a.candidate, a.results)
        print(json.dumps(obj, sort_keys=True, allow_nan=False))
    else:
        check(a.out is not None and a.pin and not a.results, "invalid mode")
        # Process-local adapters to reuse the existing TP4 environment guards.
        runner.plan = plan
        runner.test_frame = test_frame
        runner.run(a.candidate, a.out, a.pin)
