"""PRESERVE weight-only probe on the exact archived mixed TP4 inputs.

No changes to the model, native GEMMs, reductions or held FFN replay files.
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
from audit_tw import check, identity, read, sha

ARMS = ("native", "preserve", "weave", "weave_preserve")
N = runner.WARM + runner.PAIRS
CAP = 32 * 1024 * 1024
WEIGHTS = ("wup", "wq")
CAPTURE = "8331460ac2dc1a241ab1abb1256a259aae3a367e2faf6865588d8bc0db8ee04b"
reference_plan = runner.plan


def sequence(i):
    return [ARMS[(i+j) % 4] for j in (0, 1, 3, 2)]


def plan(root, rank=None):
    original, frames = reference_plan(root, rank)
    check(original["plan_sha"] == CAPTURE, "unexpected capture")
    pins = dict(original["sources"])
    pins.update({name: sha(HERE / name) for name in ("preserve.py", "preserve_owner.sh")})
    cfg = dict(sources=pins, plan_sha=CAPTURE, arms=list(ARMS), max_bytes_per_weight=CAP,
               targets=list(WEIGHTS), warm=runner.WARM, pairs=runner.PAIRS,
               trace=list(tw_stream.FIELDS), outputs=list(runner.OUTPUTS))
    cfg["pin"] = identity(cfg)
    return cfg, frames


def execute(t, d, ar, norm, arm, order, k, comm, ahead, prefetch, trace=False):
    """Issue a single lookahead per consumer before its first reduction."""
    if arm == "native":
        return tw_stream.compute(t, d, ar, norm, trace=trace), {}
    if arm == "weave":
        return tw_stream.compute(t, d, ar, norm, order, k, comm, trace), {}
    check(arm in ("preserve", "weave_preserve"), "unknown arm")
    split = arm == "weave_preserve"
    trigger = {0: "wup", 2 if split else 1: "wq"}
    held, marks = [], {}
    count = 0

    def event():
        e = t.npu.Event(enable_timing=trace)
        e.record()
        held.append(e)
        return e

    def reduce(y):
        nonlocal count
        if trace:
            y = y.clone()
        weight = trigger.get(count)
        count += 1
        if weight is None:
            return ar(y)
        origin = t.npu.current_stream()
        ready = event()
        with t.npu.stream(ahead):
            ahead.wait_event(ready)
            if trace:
                p0 = event()
            prefetch(d[weight], None, CAP)
            done = event()
        if trace:
            a0 = event()
        result = ar(y)
        if trace:
            marks[weight] = (ready, p0, done, a0, event())
        # Enqueue the join on the producer stream before AddNorm. No relaxed
        # hand-off, late prefetch spilling into the next arm or hidden work.
        origin.wait_event(done)
        return result

    args = (order, k, comm) if split else (None, None, None)
    value = tw_stream.compute(t, d, reduce, norm, *args, trace=trace)
    check(count == (4 if split else 2), "unexpected reduction count")
    return value, marks


def windows(marks):
    result = {}
    for key, (base, a, b, c, d) in marks.items():
        p0, p1, ar0, ar1 = (base.elapsed_time(ev) for ev in (a, b, c, d))
        result[key] = [p0, p1, ar0, ar1]
    return result


def test_frame(t, dist, d, stream, norm):
    import torch_npu
    prefetch = getattr(torch_npu, "npu_prefetch", None)
    check(callable(prefetch), "missing torch_npu.npu_prefetch")
    check(all(d[w].numel()*d[w].element_size() >= CAP and d[w].dtype == t.bfloat16
              and d[w].storage_offset() == 0 for w in WEIGHTS), "invalid weight extent")
    n = len(d["x"])
    k = ((n + 23) // 24) * 12
    order = tw_stream.indices(t, d["x"].device, n, k)
    ahead = t.npu.Stream()

    def ar(y):
        dist.all_reduce(y)
        return y

    def agree(ok):
        flag = t.tensor([int(ok)], dtype=t.int32, device=d["x"].device)
        return int(ar(flag).item()) == 4

    def keep(y):
        return ar(y.clone())

    result = dict(cut=k, trace={}, windows={}, samples=[])
    for arm in ARMS:
        dist.barrier()
        t.npu.synchronize()
        operation = keep if arm in ("native", "weave") else ar
        out, marks = execute(t, d, operation, norm, arm, order, k, stream, ahead, prefetch, True)
        t.npu.synchronize()
        result["windows"][arm] = windows(marks)
        bad = runner.failed(t, out, d, tw_stream.FIELDS)
        del out, marks
        result["trace"][arm] = bad
        if not agree(not bad):
            return result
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
            out, _ = execute(t, d, ar, norm, arm, order, k, stream, ahead, prefetch)
            end.record()
            end.synchronize()
            peak = t.npu.max_memory_allocated() - base
            ms = start.elapsed_time(end)
            bad = runner.failed(t, out, d, runner.OUTPUTS)
            del out
            row["values"][arm] = dict(ms=ms, base=base, peak=peak, failed=bad)
            if not agree(not bad):
                return result
    result["complete"] = True
    return result


def overlap(mark):
    a, b, c, d = mark
    check(all(type(x) in (float, int) and isfinite(x) for x in mark)
          and 0 <= a <= b and 0 <= c <= d, "broken timing events")
    return max(0, min(b, d) - max(a, c))


def summarize(geometry, workers):
    step, layer, n = geometry
    check(len(workers) == 4, "incomplete ranks")
    edges = {}
    for w in workers:
        check((w["step"], w["layer"], w["rows"]) == geometry
              and w["cut"] == ((n+23)//24)*12 and w.get("complete") is True
              and w["trace"] == {arm: [] for arm in ARMS} and len(w["samples"]) == N
              and set(w["windows"]) == set(ARMS), "rank geometry or numerics")
        for a in ARMS:
            expected = WEIGHTS if a in ("preserve", "weave_preserve") else ()
            check(set(w["windows"][a]) == set(expected), "missing prefetch window")
            for key in expected:
                edges.setdefault(a+"."+key, []).append(overlap(w["windows"][a][key]))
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
                      and type(x["ms"]) in (float, int) and isfinite(x["ms"])
                      and x["ms"] > 0, "missing or failed sample")
            if i >= runner.WARM:
                times[arm].append(max(x["ms"] for x in samples))
                peaks[arm].append(max(x["peak"] for x in samples))

    def pair(a, b):
        delta = [x-y for x, y in zip(times[a], times[b])]
        by_order = [median(v for i, v in enumerate(delta)
                           if (sequence(i+runner.WARM).index(a) < sequence(i+runner.WARM).index(b)) == first)
                    for first in (True, False)]
        return dict(median_ms_saved=median(delta), wins=sum(v > 0 for v in delta),
                    by_order_ms_saved=by_order, peak_bytes_saved=max(peaks[a])-max(peaks[b]))
    return dict(step=step, layer=layer, rows=n, trace_overlap_ms=edges,
                arms={a: dict(median_ms=median(times[a]), peak_bytes=max(peaks[a])) for a in ARMS},
                preserve_on_native=pair("native", "preserve"),
                preserve_on_weave=pair("weave", "weave_preserve"),
                joint_on_native=pair("native", "weave_preserve"))


def audit(root, out):
    cfg, _ = plan(root)
    check(read(out.parent / "exit_code") == 0, "owner exit")
    runner.tw_inputs.private(out)
    paths = [out / f"rank-{i}.json" for i in range(4)]
    check(set(out.iterdir()) == set(paths) and all(not p.is_symlink() for p in paths),
          "unexpected receipts")
    reports = [read(p) for p in paths]
    for i, r in enumerate(reports):
        check((r["rank"], r["physical"]) == (i, i+2) and r["config"] == cfg
              and len(r["frames"]) == len(runner.FRAMES), "rank or source mismatch")
    rows = [summarize(g, [r["frames"][i] for r in reports]) for i, g in enumerate(runner.FRAMES)]
    def enough(metric, arm):
        return all(r[metric]["wins"] >= 6 and min(r[metric]["by_order_ms_saved"]) > 0
                   and r[metric]["peak_bytes_saved"] >= 0
                   and all(median(r["trace_overlap_ms"][arm+"."+w]) > 0 for w in WEIGHTS)
                   for r in rows)
    return dict(config=cfg, ranks_sha256=[sha(p) for p in paths], frames=rows,
                screen_native=enough("preserve_on_native", "preserve"),
                screen_weave=enough("preserve_on_weave", "weave_preserve"),
                measured_cache_hits=False, model_claim=False)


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
        runner.plan = plan
        runner.test_frame = test_frame
        runner.run(a.candidate, a.out, a.pin)
