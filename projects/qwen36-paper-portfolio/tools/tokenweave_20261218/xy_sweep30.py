"""XY-Serve §§5.3,6.3. Single-NPU synthetic BF16 search and blind-height replay.

Qwen2/Llama2 use TP1 projection dimensions. q38 uses single TP4 shards.
Calibration compares three inter-core orders. Each held-out height queries
the frozen calibration table without re-searching. The final lookup allows
only exactly verified raw dimensions on the same host, device and sources.
This records linear events only, never attention or service throughput.
"""
import argparse
import ctypes
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import median

import torch

HERE = Path(__file__).resolve().parent
TILE = (128, 128, 64)
GROUPS = (1, 4, 8)
# (input K, output N), merged Gate+Up and QKV weights in [N,K] order.
SUITES = {
    "qwen2": {"qkv": (3584, 4608), "o": (3584, 3584),
              "gateup": (3584, 37888), "down": (18944, 3584)},
    "llama2": {"qkv": (4096, 12288), "o": (4096, 4096),
               "gateup": (4096, 22016), "down": (11008, 4096)},
    "q38": {"qkvz": (5120, 4096), "qkv": (5120, 3584), "o": (1536, 5120),
            "gateup": (5120, 8704), "down": (4352, 5120)},
}


def heights(suite, quick):
    train = {128} if quick else {1, 16, 128, 256, 512, 1024, 2048, 4096}
    if suite == "q38":
        train.update((2346, 2610) if quick else (2304, 2346, 2576, 2592, 2610, 2688))
    test = {bucket(m)-15 for m in train}
    assert not train.intersection(test)
    return sorted(train), sorted(test)


def bucket(m):
    return ((m+TILE[0]-1)//TILE[0])*TILE[0]


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def identity(impl, npu, triton):
    if Path(impl.__file__).resolve() != HERE/"xy_linear30.py" or tuple(impl.TILE) != TILE:
        raise RuntimeError("unexpected kernel source or tile")
    phy = ctypes.c_int32(-1)
    rc = ctypes.CDLL("libascendcl.so").aclrtGetPhyDevIdByLogicDevId(0, ctypes.byref(phy))
    if rc or phy.value not in range(2, 6) or torch.npu.current_device() != 0:
        raise RuntimeError("device outside physical 2..5 or not logical 0")
    return dict(boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                physical=phy.value, logical=0, device=torch.npu.get_device_name(0),
                torch=str(torch.__version__), torch_npu=str(npu.__version__),
                triton=str(triton.__version__), dtype="BF16", layout="ND_NK",
                tile=list(TILE), sources={p: sha256((HERE/p).read_bytes()).hexdigest()
                                         for p in ("xy_linear30.py", "xy_sweep30.py")})


def metrics(times, m, k, n):
    if not times or not all(math.isfinite(v) and v > 0 for v in times):
        raise ValueError("invalid event timing")
    ms = median(times)
    return dict(device_ms=times, median_ms=ms, rows_per_s=m*1000/ms,
                useful_flops=2*m*k*n, useful_tflops=2*m*k*n/(1e9*ms))


def compare(a, b):
    if (a.shape != b.shape or a.dtype != torch.bfloat16 or a.dtype != b.dtype or
            a.device != b.device or not a.is_contiguous() or not b.is_contiguous()):
        raise ValueError("output ABI changed")
    # Compare BF16 storage, including the sign of zero. NaNs are never passes.
    count = int((a.view(torch.int16) != b.view(torch.int16)).sum().item())
    finite = bool(torch.isfinite(a).all().item())
    return dict(bf16_mismatches=count, finite=finite, exact=finite and count == 0)


def _invoke(impl, x, w, out, group):
    ptr = out.data_ptr()
    result = impl.invoke(x, w, out, group=group)
    if result.data_ptr() != ptr or result.shape != out.shape or out.data_ptr() != ptr:
        raise RuntimeError("candidate did not write the supplied output")
    return result


def _case(impl, npu, x, w, groups, repeats, row):
    m, k = x.shape
    n = len(w)
    ref = torch.nn.functional.linear(x, w)
    if not all(t.is_contiguous() and t.dtype == torch.bfloat16 and
               int(npu.get_npu_format(t)) == 2 for t in (x, w, ref)):
        raise ValueError("expected contiguous BF16 ND")
    if not torch.isfinite(ref).all().item():
        raise ValueError("nonfinite reference")
    # Warm all specializations before creating a timer. Missing stores fail.
    active = [0]
    for g in groups:
        row["pending_group"] = g
        trial = _invoke(impl, x, w, torch.full_like(ref, torch.nan), g)
        diff = compare(trial, ref)
        row["cases"][str(g)] = dict(preflight=diff, exact=False)
        if diff["exact"]:
            active.append(g)
        del trial
    row.pop("pending_group", None)
    # Reserve distinct outputs up front. Event pairs are queued on our own
    # stream with no readback, synchronization or CPU clock inside a pair.
    order = [g for j in range(repeats) for g in (active if j%2 == 0 else active[::-1])]
    buffers = [torch.empty_like(ref) if g else None for g in order]
    events = [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True))
              for _ in order]
    torch.npu.current_stream().synchronize()
    for i, g in enumerate(order):
        start, end = events[i]
        start.record()
        if g:
            buffers[i] = _invoke(impl, x, w, buffers[i], g)
        else:
            buffers[i] = torch.nn.functional.linear(x, w)
        end.record()
    torch.npu.current_stream().synchronize()
    row["order"] = order
    timings = {g: [] for g in active}
    checks = {g: [] for g in active}
    for (start, end), out, g in zip(events, buffers, order):
        timings[g].append(float(start.elapsed_time(end)))
        checks[g].append(compare(out, ref))
    row["native_checks"] = checks[0]
    row["native"] = metrics(timings[0], m, k, n)
    stable = all(c["exact"] for c in checks[0])
    for g in active[1:]:
        entry = row["cases"][str(g)]
        entry["timed_checks"] = checks[g]
        entry["exact"] = stable and all(c["exact"] for c in checks[g])
        if entry["exact"]:
            perf = metrics(timings[g], m, k, n)
            entry.update(timing=perf, delta_pct=100*(row["native"]["median_ms"]/perf["median_ms"]-1))
    row["native_stable"] = stable


def _key(k, n, m):
    return f"{k},{n},{bucket(m)}"


def _seal(identity, kind, entries):
    data = dict(binding=identity, kind=kind, entries=entries)
    return dict(data, sha256=digest(data))


def _lookup(table, identity, k, n, m, kind):
    """Fail closed on stale provenance, off-table shapes or damaged records."""
    try:
        if type(m) is not int or m <= 0 or table["kind"] != kind or table["binding"] != identity:
            return None
        if digest({key: table[key] for key in ("binding","kind","entries")}) != table["sha256"]:
            return None
        hit = table["entries"][_key(k, n, m)]
        if (hit["group"] not in GROUPS or type(hit["group"]) is not int or
                (kind == "verified" and m not in hit["verified_m"])):
            return None
        return hit["group"]
    except (KeyError, TypeError, ValueError):
        return None


def online_group(table, identity, k, n, m):
    """Return None for native F.linear, including unseen rows in a known bucket."""
    return _lookup(table, identity, k, n, m, "verified")


def _calibrate(binding, rows):
    buckets = {}
    for r in rows:
        buckets.setdefault(_key(r["k"], r["n"], r["m"]), []).append(r)
    entries = {}
    for key, cluster in buckets.items():
        scores = {}
        for g in GROUPS:
            cases = [r["cases"].get(str(g)) for r in cluster]
            if all(c and c["exact"] for c in cases):
                scores[g] = sum(math.log(c["timing"]["median_ms"]/r["native"]["median_ms"])
                                for c,r in zip(cases,cluster))/len(cluster)
        if scores:
            # Search table only. Blind heights may disqualify an entire bucket.
            entries[key] = dict(group=min(scores, key=scores.get),
                                train_m=sorted(r["m"] for r in cluster))
    return _seal(binding, "search", entries)


def _validated(binding, search, training, holdout):
    entries = {}
    for r in holdout:
        k, n, m = r["k"], r["n"], r["m"]
        g = _lookup(search, binding, k, n, m, "search")
        if g is None or r["selected"] != g:
            continue
        key = _key(k, n, m)
        trained = [s for s in training if _key(s["k"],s["n"],s["m"]) == key]
        heights = sorted(s["m"] for s in trained)
        if not heights or m in heights or heights != search["entries"][key]["train_m"]:
            continue
        cases = [s["cases"].get(str(g)) for s in trained + [r]]
        if all(c and c["exact"] and c["delta_pct"] > 0 for c in cases):
            entries[key] = dict(group=g, verified_m=sorted(heights+[m]))
    return _seal(binding, "verified", entries)


def _sweep(report, impl, npu, triton):
    quick = report["quick"]
    suite = report["suite"]
    train, test = heights(suite, quick)
    repeats = 2 if quick else 4
    binding = identity(impl, npu, triton)
    report.update(binding=binding, train_m=train, holdout_m=test, repeats=repeats,
                  groups=list(GROUPS), protocol="synthetic seeded CPU BF16 to ND, "
                  "F.linear vs preallocated invoke, event queue only, useful 2MNK, "
                  "not model tokens/s, no peak-TFLOPS assumption",
                  calibration=[], holdout=[])
    # One deterministic weight per role. Held-out M and x never enter the
    # offline search. Generate only one active role's data at a time.
    for phase, sizes in (("calibration", train), ("holdout", test)):
        if identity(impl, npu, triton) != binding:
            raise RuntimeError("source or device changed")
        for i, (name, (k, n)) in enumerate(SUITES[suite].items()):
            seed = 30000 + 10000*i
            gen = torch.Generator(device="cpu")
            w = torch.randn((n,k), dtype=torch.bfloat16, generator=gen.manual_seed(seed)).to("npu:0")
            for m in sizes:
                selected = (None if phase == "calibration" else
                            _lookup(report["search"], binding, k, n, m, "search"))
                row = dict(role=name, seed_w=seed, seed_x=seed+m, k=k, n=n, m=m,
                           rounded_m=bucket(m), selected=selected, cases={})
                report[phase].append(row)
                groups = GROUPS if phase == "calibration" else (() if selected is None else (selected,))
                x = torch.randn((m,k), dtype=torch.bfloat16,
                                generator=gen.manual_seed(seed+m)).to("npu:0")
                _case(impl, npu, x, w, groups, repeats, row)
                del x
            del w
            print(phase, name, len(sizes), flush=True)
        if phase == "calibration":
            report["search"] = _calibrate(binding, report["calibration"])
    if identity(impl, npu, triton) != binding:
        raise RuntimeError("source or device changed")
    table = _validated(binding, report["search"], report["calibration"], report["holdout"])
    report["table"] = table
    for row in report["holdout"]:
        hit = online_group(table, binding, row["k"], row["n"], row["m"])
        row["route"] = "native" if hit is None else "group_"+str(hit)
    report["active_holdouts"] = sum(r["route"] != "native" for r in report["holdout"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=tuple(SUITES), required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.output.is_absolute():
        parser.error("--output must be absolute")
    report = dict(suite=args.suite, quick=args.quick, complete=False, formal=False,
                  synthetic=True, per_device_only=True)
    # One failure receipt, no implicit compiler retry or silent fallback.
    with os.fdopen(os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as f:
        try:
            import torch_npu
            import triton
            import xy_linear30
            torch.npu.set_device(0)
            stream = torch.npu.Stream()
            with torch.no_grad(), torch.npu.stream(stream):
                _sweep(report, xy_linear30, torch_npu, triton)
                stream.synchronize()
            report["complete"] = True
        except Exception as exc:
            report.pop("table", None)
            report["error"] = dict(type=type(exc).__name__, detail=str(exc)[:800])
            raise
        finally:
            json.dump(report, f, sort_keys=True, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
