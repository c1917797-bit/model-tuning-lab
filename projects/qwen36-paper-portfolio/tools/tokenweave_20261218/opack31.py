"""Single-rank structural test. Original input order -> three packed O outputs.

Under MAIN: C=... NK31=... python -B opack31.py --rank 0 --include-gdn
Offline: python3 -B opack31.py --audit r0.json r1.json r2.json r3.json

One NK projection removes the three activation gathers but delays the first
collective until the full projection completes. No HCCL or overlap claim.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time
from types import CodeType, FunctionType

PARENT = "635a872efc324283b41b317faf428b440550247f6858a62e3d85e50e36792ce0"
AUDITOR = "32a8b1e87c2276ea654a1c0a9aa182eaddfcd6289142ceb49dc34c3e1ccf5174"
SCOPE = "three native O gathers and GEMMs vs one natural-input packed-output NK GEMM"


def check(ok, label):
    if not ok:
        raise ValueError("opack31: " + label)


def digest(path):
    return sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def identity():
    return dict(source_sha256=digest(__file__), parent_source_sha256=PARENT,
                scope=SCOPE, structural_change=True, distributed=False,
                first_reduction_ready="only after whole-frame GEMM",
                extra_peak_accounting="B includes additional resident int32 inverse")


def bind(fn, **replacements):
    def names(code):
        yield from code.co_names
        for value in code.co_consts:
            if isinstance(value, CodeType):
                yield from names(value)
    used = set(names(fn.__code__))
    check(all(k in used and k in fn.__globals__ for k in replacements),
          "unexpected binding")
    return FunctionType(fn.__code__, {**fn.__globals__, **replacements},
                        fn.__name__, fn.__defaults__, fn.__closure__)


def inverse(rows):
    import torch
    check(len(rows) == 3 and all(x.ndim == 1 and x.dtype == torch.long
          and x.device.type == "cpu" and len(x) for x in rows), "selectors")
    packed_to_logical = torch.cat(rows)
    positions = torch.arange(len(packed_to_logical), dtype=torch.long, device="cpu")
    check(torch.equal(packed_to_logical.sort().values, positions), "not a permutation")
    dest = torch.empty_like(positions, dtype=torch.int32)
    dest[packed_to_logical] = positions.int()
    check(torch.equal(packed_to_logical[dest.long()], positions)
          and torch.equal(dest[packed_to_logical].long(), positions), "inverse")
    return dest


def packed(x, w, impl, dest, widths, group, guard=False):
    check(sum(widths) == len(x) == len(dest) and len(widths) == 3, "pieces")
    if guard:
        buf = x.new_full((len(x)+256, len(w)), 37.25)
        y = buf[128:-128]
        y.fill_(float("nan"))
    else:
        y = x.new_empty((len(x), len(w)))
    check(impl.invoke(x, w, y, group=group, dest=dest) is y, "output identity")
    if guard:
        check(bool((buf[:128].cpu() == 37.25).all() and (buf[-128:].cpu() == 37.25).all()),
              "output guard")
    return y.split(widths, dim=0)


def preflight(x, w, rows, targets, impl, dest, group):
    import o31
    outputs = packed(x, w, impl, dest, tuple(map(len, rows)), group, True)
    pieces = [o31.mismatch(y, t, idx) for y, t, idx in zip(outputs, targets, rows)]
    check(len(pieces) == 3, "incomplete packed projection")
    return dict(pieces=pieces, exact=all(p["count"] == 0 and p["finite"] for p in pieces))


def measure(x, native_w, w, selectors, targets, impl, group, dest):
    import torch
    import o31
    widths = tuple(map(len, selectors))
    extra = dest.numel() * dest.element_size()

    def parent():
        return tuple(torch.nn.functional.linear(torch.index_select(x, 0, idx), native_w)
                     for idx in selectors)

    def direct():
        return packed(x, w, impl, dest, widths, group)

    calls = dict(A=parent, B=direct)
    expected = [v.to(x.device) for v in targets]
    start, stop = (torch.npu.Event(enable_timing=True) for _ in range(2))
    start.record()
    stop.record()
    torch.npu.synchronize()

    def sample(arm):
        call = calls[arm]
        torch.npu.synchronize()
        base = torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        t = time.perf_counter_ns()
        start.record()
        for _ in range(o31.BURST):
            out = call()
        stop.record()
        torch.npu.synchronize()
        wall_ms = (time.perf_counter_ns() - t) / 1e6 / o31.BURST
        peak = int(torch.npu.max_memory_allocated() - base)
        device_ms = start.elapsed_time(stop) / o31.BURST
        check(len(out) == 3 and peak >= 0, "output or peak")
        changes = torch.stack([(v.view(torch.int16) != ref.view(torch.int16)).sum(dtype=torch.int32)
                               for v, ref in zip(out, expected)]).cpu().tolist()
        return dict(wall_ms=wall_ms, device_ms=device_ms, peak=peak+(extra if arm == "B" else 0),
                    dynamic_peak=peak, changes=changes)

    records = []
    for i in range(-o31.WARM, o31.N):
        row = dict(order="BA" if i % 2 else "AB")
        records.append(row)
        for arm in row["order"]:
            row[arm] = sample(arm)
            if any(row[arm]["changes"]):
                return dict(exact=False, eligible=False, rejected=arm, pairs=records)
    return dict(exact=True, pairs=records, **o31.summarize(records[o31.WARM:]))


def one(root, rank, f, impl, npu):
    import o31
    import torch
    frozen = {}

    def prepare(x, gold):
        rows, selectors, targets = o31.layout(x, gold)
        host = inverse(rows)
        frozen.update(host=host, dest=host.to(x.device))
        return rows, selectors, targets

    def audit_dest():
        check(torch.equal(frozen["dest"].cpu(), frozen["host"]), "destination mutation")

    def probe(x, w, selectors, targets, rows, kernel=None, group=None):
        if kernel is None:
            return o31.probe(x, w, selectors, targets, rows)
        audit_dest()
        trial = preflight(x, w, rows, targets, kernel, frozen["dest"], group)
        audit_dest()
        return trial

    def timed(*args):
        result = measure(*args, dest=frozen["dest"])
        audit_dest()
        return result

    # Preserve the frozen x/wo/o, ND and captured-format native checks,
    # original 3 pieces, raw digests, group order, and input mutation guard.
    run = bind(o31.one, layout=prepare, probe=probe, measure=timed)
    row = run(root, rank, f, impl, npu)
    row.update(inverse_sha256=o31.digest(frozen["host"]), inverse_bytes=4*f["rows"])
    return row


def screen(rank, include_gdn):
    import o31
    import torch
    check(digest(o31.__file__) == PARENT, "parent changed")
    with torch.no_grad():
        report = bind(o31.screen.__wrapped__, one=one)(rank, include_gdn)
    report.update(identity())
    return report


def map_digest(n):
    """Independent inverse from 12 logical zones, in CPU int32 little endian."""
    from struct import pack
    m = ((n+576)//1152)*32
    k = 12*m
    ids = []
    tail = 2*k
    for j in range(12):
        count = (n*(j+1)+11)//12 - (n*j+11)//12 - 2*m
        for offset, size in ((j*m, m), (k+j*m, m), (tail, count)):
            ids.extend(range(offset, offset+size))
        tail += count
    check(len(ids) == tail == n and sorted(ids) == list(range(n)), "inverse geometry")
    return sha256(pack("<"+str(n)+"i", *ids)).hexdigest()


def consensus(reports):
    import o31_consensus as c
    check(digest(c.__file__) == AUDITOR and c.EXPECTED["source_sha256"] == PARENT,
          "parent auditor changed")
    expected = {**c.EXPECTED, **identity()}
    # A new source and scope are mandatory for this structural trial.
    # Reuse the original cross-rank numerical and performance gates unchanged.
    result = bind(c.analyze, EXPECTED=expected)(reports)
    for r in reports:
        for f in r["frames"]:
            check(f["inverse_bytes"] == 4*f["rows"] and
                  f["inverse_sha256"] == map_digest(f["rows"]), "inverse evidence")
            for g in f["groups"]:
                if g["timing"] is None:
                    continue
                for item in g["timing"]["pairs"]:
                    for arm in item["order"]:
                        if arm not in item:
                            continue  # already verified early numerical rejection
                        rec = item[arm]
                        peak = rec["dynamic_peak"]
                        check(type(peak) is int and peak >= 0 and
                              rec["peak"] == peak + (f["inverse_bytes"] if arm == "B" else 0),
                              "index storage omitted")
    result.update(trial=identity(), auditor_sha256=AUDITOR, overlap_measured=False)
    return result


def review(paths):
    import o31_consensus as c
    payloads = [f.read_bytes() for f in paths]
    reports = [json.loads(b, object_pairs_hook=c.unique) for b in payloads]
    result = consensus(reports)
    result["rank_receipts_sha256"] = {r["rank"]: sha256(b).hexdigest()
                                      for r, b in zip(reports, payloads)}
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--rank", type=int, choices=range(4))
    action.add_argument("--audit", type=Path, nargs=4)
    cli.add_argument("--include-gdn", action="store_true")
    args = cli.parse_args()
    if args.audit and args.include_gdn:
        cli.error("--include-gdn only applies to a new device run")
    report = review(args.audit) if args.audit else screen(args.rank, args.include_gdn)
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    raise SystemExit(0 if report["exact"] else 2)
