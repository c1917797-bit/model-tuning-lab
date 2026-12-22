"""Rank-0 XY-Serve Q edge diagnostic on the four retained mixed prefill frames.

Run only after MAIN admission in the bound interpreter. C is the immutable
capture directory. A is the parent three linears plus its 36-span merge.
B preserves all three cuts and writes logical rows directly. BA is untouched.
The frame loader independently checks A against the recorded native output.
No distributed initialization, performance extrapolation or model hook.
"""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import median
import time

import torch

import xy_frame30 as frame

GROUPS = (1, 4, 8)
WARM, PAIRS, BURST = 2, 12, 6
FLOOR_MS = 0.261
BF = torch.bfloat16


def check(ok, why):
    if not ok:
        raise RuntimeError("xy_check30: " + why)


def selected(groups):
    check(0 < len(groups) == len(set(groups)) and
          all(type(g) is int and g in GROUPS for g in groups), "invalid or repeated group")
    return tuple(groups)


def destinations(xs, idx):
    n = sum(len(x) for x in xs)
    check(len(xs) == 3 and all(len(x) > 0 for x in xs) and len(idx) == n and
          all(type(i) is int for i in idx) and sorted(idx) == list(range(n)),
          "expected complete packed-to-logical permutation")
    table = torch.tensor(idx, dtype=torch.int32, device="cpu")
    # Separate allocations keep every index vector at offset zero.
    return tuple(p.clone().to(xs[0].device) for p in table.split([len(x) for x in xs]))


def unpack(step, xs, w, idx, ref):
    k, order, spans = frame._layout(len(ref))
    n = len(ref)
    check((step, n) in {(s, rows) for s, _, rows in frame.FRAMES}
          and list(idx) == order and len(spans) == 36
          and tuple(map(len, xs)) == (k, k, n-2*k), "layout drift")
    check(w.shape == (3584 if step in (35, 55) else 4096, 5120)
          and all(x.shape[1:] == (5120,) for x in xs)
          and ref.shape == (n, len(w))
          and all(x.dtype == BF and x.device == w.device and x.is_contiguous()
                  for x in (*xs, w, ref)), "geometry")
    return spans, destinations(xs, idx)


def digest(x):
    return sha256(x.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()


def mismatches(y, ref):
    check(y.shape == ref.shape and y.dtype == ref.dtype == BF and
          y.device.type == ref.device.type == "cpu" and y.ndim == 2, "comparison geometry")
    bad = y.contiguous().view(torch.int16) != ref.contiguous().view(torch.int16)
    return int(torch.count_nonzero(bad))


def guard_output(ref):
    # A full trailing tile catches a missing valid-row predicate at the end.
    host = torch.full((len(ref)+257, ref.size(1)), float("nan"), dtype=BF, device="cpu")
    host[:1].fill_(37.25)
    host[-256:].fill_(-91.5)
    return host


def preflight(invoke, xs, w, ids, ref, group):
    """Check all rows after *each* piece, including as-yet unwritten lanes."""
    golden = ref.cpu()
    check(bool(torch.isfinite(golden).all()), "nonfinite parent")
    expected = guard_output(golden)
    buf = expected.to(w.device, copy=True)
    view = buf[1:-256]
    result = []
    touched = torch.zeros(len(ref), dtype=torch.bool, device="cpu")
    offset = 0
    for part, (x, dest) in enumerate(zip(xs, ids)):
        rows = dest.cpu().long()
        out = invoke(x, w, view, group=group, dest=dest)
        check(out is view, "candidate did not return supplied output")
        got = buf.cpu()
        y = got[1:-256]
        prefix = mismatches(got[:1], expected[:1])
        suffix = mismatches(got[-256:], expected[-256:])
        future = ~touched
        future[rows] = False
        previous = mismatches(y[touched], expected[1:-256][touched])
        pending = mismatches(y[future], expected[1:-256][future])
        actual = y.index_select(0, rows)
        target = golden.index_select(0, rows)
        diff = actual.view(torch.int16) != target.view(torch.int16)
        count = int(torch.count_nonzero(diff))
        first = None
        if count:
            flat = int(diff.reshape(-1).to(torch.uint8).argmax())
            local, col = divmod(flat, w.size(0))
            first = dict(piece_row=local, packed_row=offset+local,
                         logical_row=int(rows[local]), column=col)
        nonfinite = int(torch.count_nonzero(~torch.isfinite(actual)))
        result.append(dict(piece=part, rows=len(x), values=actual.numel(), differing=count,
                           first=first, nonfinite=nonfinite, prefix_writes=prefix,
                           suffix_writes=suffix, prior_clobbers=previous, pending_writes=pending))
        # Preserve actual output of earlier pieces for the clobber detector.
        # Full-output equality below is always against the original golden.
        expected[1:-256][rows] = actual
        touched[rows] = True
        offset += len(x)
        if prefix or suffix:
            break
    total = mismatches(y, golden)
    exact = (len(result) == 3 and bool(touched.all()) and total == 0 and
             all(not any(r[k] for k in ("differing", "nonfinite", "prefix_writes",
                                        "suffix_writes", "prior_clobbers", "pending_writes"))
                 for r in result))
    return dict(pieces=result, differing=total, compared=golden.numel(), exact=exact,
                boundary_damage=any(r["prefix_writes"] or r["suffix_writes"] for r in result))


def clock(pairs, field):
    check(len(pairs) == PAIRS, "expected 12 pairs")
    a = [p["A"][field] for p in pairs]
    b = [p["B"][field] for p in pairs]
    check(all(math.isfinite(v) and v > 0 for v in a+b), "invalid timing")
    check([p["order"] for p in pairs] == ["AB", "BA"] * (PAIRS // 2), "order changed")
    savings = [left - right for left, right in zip(a, b)]
    by_order = {s: median(savings[j::2]) for j, s in enumerate(("AB", "BA"))}
    wins = sum(d > 0 for d in savings)
    saved = median(savings)
    return dict(parent_ms=median(a), direct_ms=median(b), wins=wins,
                median_ms_saved=saved, median_ms_saved_by_order=by_order,
                passed=wins >= 7 and min(by_order.values()) > 0 and saved >= FLOOR_MS)


def summarize(pairs, resident):
    wall, device = (clock(pairs, field) for field in ("wall_ms", "device_ms"))
    peaks = {a: max(p[a]["peak"] for p in pairs) for a in ("A", "B")}
    return dict(wall=wall, device=device, peak_bytes=peaks, direct_index_bytes=resident,
                eligible=wall["passed"] and device["passed"] and
                peaks["B"] + resident <= peaks["A"])


def measure(invoke, xs, w, ids, ref, spans, group):
    cpu = ref.cpu()
    def direct():
        out = torch.empty_like(ref)
        for x, dest in zip(xs, ids):
            check(invoke(x, w, out, group=group, dest=dest) is out, "output identity")
        return out

    calls = {"A": lambda: frame._parent(xs, w, spans), "B": direct}
    start, stop = (torch.npu.Event(enable_timing=True) for _ in range(2))
    start.record()
    stop.record()
    torch.npu.synchronize()

    def sample(call):
        torch.npu.synchronize()
        base = torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        tick = time.perf_counter_ns()
        start.record()
        for _ in range(BURST):
            out = call()
        stop.record()
        torch.npu.synchronize()
        wall = (time.perf_counter_ns()-tick) / 1e6
        peak = torch.npu.max_memory_allocated() - base
        device = float(start.elapsed_time(stop))
        check(peak >= 0, "negative peak")
        diff = mismatches(out.cpu(), cpu)
        return dict(wall_ms=wall/BURST, device_ms=device/BURST, peak=peak, differing=diff)

    pairs = []
    for i in range(-WARM, PAIRS):
        order = "BA" if i % 2 else "AB"
        row = dict(order=order)
        pairs.append(row)
        for arm in order:
            row[arm] = sample(calls[arm])
            if row[arm]["differing"]:
                return dict(exact=False, eligible=False, rejected_arm=arm, pairs=pairs)
    resident = sum(x.numel()*x.element_size() for x in ids)
    return dict(exact=True, pairs=pairs, **summarize(pairs[WARM:], resident))


@torch.no_grad()
def screen(device, groups):
    import torch_npu
    import xy_linear30 as candidate
    groups = selected(groups)
    torch.npu.set_device(device)
    physical = frame.tw_capture.physical(device)
    check(torch.npu.current_device() == device and physical in (2, 3, 4, 5),
          "unexpected logical/physical device")
    check(not torch.distributed.is_initialized(), "single device only")
    torch.set_num_threads(1)
    records = []
    for step, xs, w, idx, ref in frame.frames(os.environ["C"], f"npu:{device}"):
        spans, ids = unpack(step, xs, w, idx, ref)
        baseline = [digest(x) for x in (*xs, w, *ids)]
        golden = digest(ref)
        for g in groups:
            result = preflight(candidate.invoke, xs, w, ids, ref, g)
            row = dict(step=step, group=g, capture_checked_by_parent=True,
                       parent_digest=golden, preflight=result, timing=None)
            records.append(row)
            check(baseline == [digest(x) for x in (*xs, w, *ids)], "preflight input mutation")
            if result["boundary_damage"]:
                break
            if result["exact"]:
                row["timing"] = measure(candidate.invoke, xs, w, ids, ref, spans, g)
                check(baseline == [digest(x) for x in (*xs, w, *ids)], "timed input mutation")
        if result["boundary_damage"]:
            break
    check(torch.npu.current_device() == device and frame.tw_capture.physical(device) == physical
          and not torch.distributed.is_initialized(), "execution scope changed")
    complete = [(r["step"], r["group"]) for r in records] == [
        (step, g) for step, _, _ in frame.FRAMES for g in groups]
    exact = complete and all(r["preflight"]["exact"] and r["timing"]["exact"] for r in records)
    candidates = [g for g in groups if complete and all(
        r["timing"] and r["timing"]["eligible"] for r in records if r["group"] == g)]
    return dict(rank=0, capture=frame.CAPTURE, logical=device, physical=physical,
                torch=torch.__version__, torch_npu=torch_npu.__version__,
                scripts={m: sha256(Path(p).read_bytes()).hexdigest() for m, p in
                         (("frame", frame.__file__), ("check", __file__),
                          ("kernel", candidate.__file__))},
                groups=groups, complete=complete, exact=exact, frames=records,
                eligible_groups=candidates, floor_ms=FLOOR_MS, warm_pairs=WARM,
                pairs=PAIRS, burst=BURST, timed_check="last output per burst",
                distributed=False, formal=False, model=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", type=int, default=0, help="Admitted logical device")
    cli.add_argument("--groups", nargs="+", type=int, default=list(GROUPS))
    args = cli.parse_args()
    report = screen(args.device, args.groups)
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    raise SystemExit(0 if report["exact"] else 2)
