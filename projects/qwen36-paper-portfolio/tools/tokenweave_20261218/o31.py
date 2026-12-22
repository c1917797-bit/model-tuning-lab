"""Real single-shard O projection replay, Qwen3.8 TP4 capture.

Inside MAIN admission, choose the source rank independently of visible device 0:
  C=... NK31=... python -B o31.py --rank 0 [--include-gdn]
Time all three original input gathers and projections. Outputs remain in the
packed order consumed by the first reduction. No HCCL or model timing.
"""
import argparse
from hashlib import sha256
import importlib.util
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median
import sys
import time

import torch

import xy_frame30 as frame
from tw_capture import check

PIN = "838bedaecfa04c9ed61ec04a27f574f5e0c1fb45d652776125a6e9bea7f4f912"
GROUPS = (1, 4, 8)
WARM, N, BURST = 2, 12, 6
FLOOR = 0.261
BF = torch.bfloat16


def kernel():
    path = Path(os.environ["NK31"]).resolve(strict=True) / "xy_linear30.py"
    check(path.is_file() and not path.is_symlink(), "invalid nk path")
    src = path.read_bytes()
    check(sha256(src).hexdigest() == PIN, "nk source changed")
    name = "xy_nk_o31"
    spec = importlib.util.spec_from_file_location(name, path)
    impl = importlib.util.module_from_spec(spec)
    sys.modules[name] = impl
    exec(compile(src, str(path), "exec"), impl.__dict__)
    check(tuple(impl.TILE) == (128, 256, 256), "nk tile")
    return impl


def selected(include_gdn):
    return tuple((s, l, n) for s, l, n in frame.FRAMES if include_gdn or l % 4 == 3)


def read(root, rank, f):
    step, layer, n = f["step"], f["layer"], f["rows"]
    check((step, layer, n) in frame.FRAMES and f["native_agrees"], "capture geometry")
    folder = root / frame.tw_inputs.PLUGIN / f"rank-{rank}"
    frame.tw_inputs.private(folder)
    path = folder / f"{step}.json"
    check(not path.is_symlink(), "metadata link")
    buf = path.read_bytes()
    check(sha256(buf).hexdigest() == f["metadata"][rank], "metadata drift")
    m = json.loads(buf)
    check((m["rank"], m["physical"], m["step"], m["layer"], sum(m["q"]))
          == (rank, rank+2, step, layer, n), "source frame identity")
    meta = m["tensors"]
    shapes = frame.tw_inputs.shapes(n, layer)
    def get(name):
        return frame._read(folder, step, name, meta[name], shapes[name])
    check(shapes["x"] == [n, 1536] and shapes["wo"] == [5120, 1536]
          and shapes["o"] == [n, 5120], "not a TP4 O projection")
    return get("x"), get("wo"), get("o"), meta


def layout(x, gold):
    n = len(x)
    k, order, spans = frame._layout(n)
    ids = torch.tensor(order, dtype=torch.long, device="cpu")
    check(sorted(order) == list(range(n)) and len(spans) == 36, "bad mapping")
    widths = (k, k, n-2*k)
    rows = ids.split(widths)
    targets = tuple(gold.index_select(0, r) for r in rows)
    restored = torch.cat([targets[i].narrow(0, start, size) for i, start, size in spans])
    frame._same(restored, gold, "logical captured O after mapped round trip")
    selectors = ids.to(x.device).split(widths)
    return rows, selectors, targets


def mismatch(y, target, idx):
    check(y.shape == target.shape and y.dtype == target.dtype == BF and
          y.is_contiguous() and y.ndim == 2, "wrong local projection")
    actual = y.cpu()
    changes = actual.view(torch.int16) != target.view(torch.int16)
    count = int(torch.count_nonzero(changes))
    first = None
    if count:
        row, col = divmod(int(changes.reshape(-1).to(torch.uint8).argmax()), y.size(1))
        first = dict(piece_row=row, logical_row=int(idx[row]), column=col)
    return dict(rows=len(y), count=count, first=first,
                finite=bool(torch.isfinite(actual).all()), elements=actual.numel())


def probe(x, w, selectors, targets, rows, impl=None, group=None):
    records = []
    for select, target, idx in zip(selectors, targets, rows):
        piece = torch.index_select(x, 0, select)
        if impl is None:
            y = torch.nn.functional.linear(piece, w)
        else:
            buf = piece.new_full((len(piece)+256, len(w)), 37.25)
            y = buf[128:-128]
            y.fill_(float("nan"))
            check(impl.invoke(piece, w, y, group=group) is y, "not supplied destination")
            check(bool((buf[:128].cpu() == 37.25).all() and (buf[-128:].cpu() == 37.25).all()),
                  "nk output guard")
        records.append(mismatch(y, target, idx))
    check(len(records) == 3, "missing projection")
    return dict(pieces=records, exact=all(p["count"] == 0 and p["finite"] for p in records))


def clock(pairs, field):
    check([r["order"] for r in pairs] == ["AB", "BA"] * (N//2), "pair schedule")
    a, b = ([r[arm][field] for r in pairs] for arm in "AB")
    check(all(isfinite(v) and v > 0 for v in a+b), "nonpositive timing")
    diffs = [av-bv for av, bv in zip(a, b)]
    by_order = {s: median(diffs[i::2]) for i, s in enumerate(("AB", "BA"))}
    wins = sum(d > 0 for d in diffs)
    return dict(native_ms=median(a), nk_ms=median(b), wins=wins, by_order=by_order,
                paired_ms_saved=median(diffs), reduction_pct=100*(1-median(b)/median(a)),
                passed=wins >= 7 and min(by_order.values()) > 0 and median(diffs) >= FLOOR)


def summarize(pairs):
    wall, device = (clock(pairs, f) for f in ("wall_ms", "device_ms"))
    peaks = {a: max(r[a]["peak"] for r in pairs) for a in "AB"}
    return dict(wall=wall, device=device, peak_bytes=peaks,
                eligible=wall["passed"] and device["passed"] and peaks["B"] <= peaks["A"])


def measure(x, native_w, w, selectors, targets, impl, group):
    def parent():
        return tuple(torch.nn.functional.linear(torch.index_select(x, 0, idx), native_w)
                     for idx in selectors)

    def direct():
        parts = []
        for idx in selectors:
            piece = torch.index_select(x, 0, idx)
            y = piece.new_empty((len(idx), len(w)))
            impl.invoke(piece, w, y, group=group)
            parts.append(y)
            del piece
        return tuple(parts)

    calls = dict(A=parent, B=direct)
    expected = [v.to(x.device) for v in targets]
    start, stop = (torch.npu.Event(enable_timing=True) for _ in range(2))
    start.record()
    stop.record()
    torch.npu.synchronize()

    def sample(call):
        torch.npu.synchronize()
        base = torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        t = time.perf_counter_ns()
        start.record()
        for _ in range(BURST):
            out = call()
        stop.record()
        torch.npu.synchronize()
        wall_ms = (time.perf_counter_ns() - t) / 1e6 / BURST
        peak = int(torch.npu.max_memory_allocated() - base)
        device_ms = start.elapsed_time(stop) / BURST
        check(len(out) == 3 and peak >= 0, "output or peak")
        changes = torch.stack([(v.view(torch.int16) != ref.view(torch.int16)).sum(dtype=torch.int32)
                               for v, ref in zip(out, expected)]).cpu().tolist()
        return dict(wall_ms=wall_ms, device_ms=device_ms, peak=peak, changes=changes)

    records = []
    for i in range(-WARM, N):
        row = dict(order="BA" if i % 2 else "AB")
        records.append(row)
        for arm in row["order"]:
            row[arm] = sample(calls[arm])
            if any(row[arm]["changes"]):
                return dict(exact=False, eligible=False, rejected=arm, pairs=records)
    return dict(exact=True, pairs=records, **summarize(records[WARM:]))


def digest(x):
    return sha256(x.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()


def one(root, rank, f, impl, npu):
    x, w, gold, meta = read(root, rank, f)
    x, w = x.to("npu:0"), w.to("npu:0")
    fmt = meta["wo"]["fmt"]
    check(fmt in (2, 29) and meta["x"]["fmt"] == 2 and
          all(t.is_contiguous() and npu.get_npu_format(t) == 2 for t in (x, w)), "ND geometry")
    native_w = npu.npu_format_cast(w, 29) if fmt == 29 else w
    check(npu.get_npu_format(native_w) == fmt, "weight format")
    rows, selectors, targets = layout(x, gold)
    pre = probe(x, native_w, selectors, targets, rows)
    nd = pre if fmt == 2 else probe(x, w, selectors, targets, rows)
    result = dict(step=f["step"], layer=f["layer"], rows=f["rows"], K=1536, N=5120,
                  pieces=list(map(len, selectors)), source_weight_fmt=fmt, nk_weight_fmt=2,
                  source_digests={key:meta[key]["sha256"] for key in ("x", "wo", "o")},
                  type="attention_o" if f["layer"] % 4 == 3 else "gdn_out",
                  native=pre, native_nd=nd, groups=[])
    if not (pre["exact"] and nd["exact"]):
        result["exact"] = False
        return result
    for g in GROUPS:
        trial = probe(x, w, selectors, targets, rows, impl, g)
        timing = measure(x, native_w, w, selectors, targets, impl, g) if trial["exact"] else None
        result["groups"].append(dict(group=g, preflight=trial, timing=timing,
                                     exact=trial["exact"] and timing["exact"]))
        check(digest(x) == meta["x"]["sha256"] and digest(w) == meta["wo"]["sha256"] and
              all(torch.equal(ids.cpu(), host) for ids, host in zip(selectors, rows)),
              "active inputs changed")
    result["exact"] = all(g["exact"] for g in result["groups"])
    return result


@torch.no_grad()
def screen(rank, include_gdn):
    import torch_npu
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    phy = frame.tw_capture.physical(0)
    check(rank in range(4) and phy in range(2, 6) and torch.npu.current_device() == 0
          and not torch.distributed.is_initialized(), "device identity")
    root = Path(os.environ["C"])
    plan = frame.tw_inputs.plan(root, hash_rank=rank)
    check(plan["plan_sha"] == frame.CAPTURE and
          tuple((r["step"], r["layer"], r["rows"]) for r in plan["frames"]) == frame.FRAMES,
          "input plan")
    impl = kernel()
    frames = [one(root, rank, f, impl, torch_npu) for f in plan["frames"]
              if (f["step"], f["layer"], f["rows"]) in selected(include_gdn)]
    check(torch.npu.current_device() == 0 and phy == frame.tw_capture.physical(0)
          and not torch.distributed.is_initialized(), "device drift")
    return dict(rank=rank, physical=phy, logical=0, capture=frame.CAPTURE,
                source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                frame_sha256=sha256(Path(frame.__file__).read_bytes()).hexdigest(),
                kernel_sha256=PIN, tile=list(impl.TILE), torch=torch.__version__,
                torch_npu=torch_npu.__version__, groups=GROUPS, floor_ms=FLOOR,
                warm_pairs=WARM, timed_pairs=N, burst=BURST, frames=frames,
                exact=all(r["exact"] for r in frames), scope="three gathers and O GEMMs",
                timed_check="last three outputs in each burst", model=False, formal=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rank", type=int, required=True, choices=range(4))
    cli.add_argument("--include-gdn", action="store_true")
    args = cli.parse_args()
    report = screen(args.rank, args.include_gdn)
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    raise SystemExit(0 if report["exact"] else 2)
