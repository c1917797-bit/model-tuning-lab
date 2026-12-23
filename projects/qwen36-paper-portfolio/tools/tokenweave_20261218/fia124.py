"""S124. Compare native FIA to v2 with materialized LSE on the intact S31 frame.

Single-rank falsification only. Both arms finish the pair before any early stop.
No service, graph, model, input rewriting or captured-answer substitution.
"""
import argparse
from hashlib import sha256
import json
from math import prod
import os
from pathlib import Path
import sys
from time import perf_counter_ns
from types import FunctionType

import fia87 as s
from fia87 import (CAPTURE, OWNER, SHAPE, API, PACKAGE, TENSORS, base, bind,
                   catalog, options, order, require, validate, args_digest)

PINS = dict(s.PINS, **{"fia87.py": "0bf3969b84f6e7f12e8eb420b95462508fd165c16ddd11aabceaeb6adef1153c"})
V2 = dict(s.V2, return_softmax_lse=True)
PLAN = dict(s.PLAN, policy="S124", v2=V2, lse_numel=150, lse_dtype="torch.float32",
            early_stop="finish both arms then stop on v2 bit difference or nonfinite score/LSE")


def source():
    return sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify():
    require(Path(s.__file__).resolve() == Path(__file__).resolve().with_name("fia87.py")
            and s.source() == PINS["fia87.py"], "S87 reader drift")
    s.verify()


def translate(kw):
    return dict(s.translate(kw), return_softmax_lse=True)


def lse_proof(t, values, device, forbidden):
    # Outside both clocks, while *all* functional returns are held live.
    require(values and all(t.is_tensor(x) and x.device == device and x.dtype == t.float32
                           and x.numel() == 150 and x.shape == values[0].shape
                           for x in values), "LSE ABI")
    stores = {x.untyped_storage().data_ptr() for x in values}
    require(len(stores) == len(values) and stores.isdisjoint(forbidden), "LSE alias")
    cpu = t.stack(values).cpu().reshape(len(values), 150).contiguous()
    return dict(dtype=str(cpu.dtype), shape=list(values[0].shape), numel=150,
                calls=len(values), nonfinite=(~t.isfinite(cpu)).sum(dim=1).tolist(),
                sha256=s.digest(cpu.view(t.uint8)))


def invoke(t, ops, kw, mode, live, scores):
    validate(t, kw)
    op = ops[mode]
    body = kw if mode == "native" else translate(kw)
    kwargs = options(body)
    require(kwargs == (base.KW if mode == "native" else V2)
            and all(body[k] is kw[k] for k in TENSORS), "FIA ABI")
    stream = t.npu.current_stream()
    clocks = [(t.npu.Event(enable_timing=True), t.npu.Event(enable_timing=True))
              for _ in range(PLAN["warm"] + PLAN["reps"])]
    held = []
    for i, (start, end) in enumerate(clocks):
        if i == PLAN["warm"]:
            stream.synchronize()
            tic = perf_counter_ns()
        start.record()
        held.append(op(**body))
        end.record()
    stream.synchronize()
    wall = perf_counter_ns() - tic
    require(t.npu.current_stream() == stream and options(body) == kwargs, "dispatch changed")
    sources = {kw[k].untyped_storage().data_ptr() for k in TENSORS}
    outputs = [score for score, _ in held]
    stores = {y.untyped_storage().data_ptr() for y in outputs}
    require(len(stores) == len(clocks) and stores.isdisjoint(sources)
            and all(tuple(y.shape) == SHAPE and y.dtype == t.bfloat16
                    and y.device == kw["query"].device for y in outputs), "score ABI")
    cpu = t.stack(outputs).cpu().contiguous()
    row = dict(mode=mode, api=API[mode], options=kwargs, fia_calls=len(held),
               ids=catalog(t, cpu, scores, live),
               ns=[round(a.elapsed_time(b)*1e6) for a, b in clocks], wall_ns=wall)
    if mode == "v2":
        row["lse"] = lse_proof(t, [x for _, x in held], kw["query"].device, sources | stores)
    return row


def failed(record, scores, reference):
    p = record.get("lse")
    count = PLAN["warm"] + PLAN["reps"]
    require(isinstance(p, dict) and p.get("dtype") == "torch.float32"
            and type(p.get("numel")) is int and p["numel"] == 150
            and isinstance(p.get("shape"), list) and all(type(x) is int and x > 0 for x in p["shape"])
            and prod(p["shape"]) == 150 and type(p.get("calls")) is int and p["calls"] == count
            and isinstance(p.get("nonfinite"), list) and len(p["nonfinite"]) == count
            and all(type(x) is int and 0 <= x <= 150 for x in p["nonfinite"])
            and s.re.fullmatch(r"[a-f0-9]{64}", p.get("sha256", "")), "LSE proof")
    return s.failed(record, scores, reference) or any(p["nonfinite"])


def inherit(fn):
    # Run the pinned S87 capture/validation code with local bindings. Leave S87 unchanged.
    return FunctionType(fn.__code__, dict(fn.__globals__, **globals()), fn.__name__)


def summarize(blocks, scores, reference):
    result = inherit(s.summarize)(blocks, scores, reference)
    records = [r for pair in blocks for r in pair]
    require(all(("lse" in r) == (r["mode"] == "v2") for r in records), "LSE arm")
    proofs = [r["lse"] for r in records if r["mode"] == "v2"]
    require(all(p["shape"] == proofs[0]["shape"] for p in proofs), "LSE shape drift")
    bad = sum(n > 0 for p in proofs for n in p["nonfinite"])
    b = result["arms"]["v2"]
    b.update(lse_calls=sum(p["calls"] for p in proofs), lse_nonfinite_calls=bad,
             lse_shape=proofs[0]["shape"], lse_dtype=proofs[0]["dtype"])
    if bad:
        b.update(rejected_block=len(blocks)-1, all_exact=False, full_screen_exact=False)
        result["exact"] = False
    return result


def audit(data):
    return inherit(s.audit)(data)


def round_trip(record):
    return inherit(s.round_trip)(record)


def capture(rank, directory, pin):
    return inherit(s.capture)(rank, directory, pin)


def run(rank, directory, pin):
    return inherit(s.run)(rank, directory, pin)


def main():
    if sys.argv[1:2] not in (["pin"], ["run"], ["audit"]):
        return inherit(s.main)()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pin", "run", "audit"))
    parser.add_argument("rank", type=int, choices=range(4))
    parser.add_argument("path", nargs="?", type=Path)
    args = parser.parse_args()
    verify()
    rank, path = args.rank, args.path
    if args.mode == "pin":
        require(path is None, "pin arguments")
        print(CAPTURE[rank])
        return 0
    require(path is not None and path.resolve(strict=True) == path, "absolute argument")
    if args.mode == "audit":
        data = json.loads(path.read_bytes())
        require(data["rank"] == rank and path.name == "fia124.json", "receipt or rank")
        print(json.dumps(audit(data), sort_keys=True, allow_nan=False))
        return 0
    owner = Path(os.environ["QWEN_RUN_EVIDENCE"])
    require(owner.resolve(strict=True) == owner and owner.name.startswith("tw124-")
            and f".physical-{rank+2}." in owner.name and os.environ["ASCEND_RT_VISIBLE_DEVICES"] == str(rank)
            and path == owner.parent/OWNER/"Aobs"/f"private31-r{rank}", "MAIN binding")
    data = run(rank, path, CAPTURE[rank])
    with (owner/"fia124.json").open("x", encoding="utf-8") as f:
        print(json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")), file=f)
    print(json.dumps(data["summary"], sort_keys=True, allow_nan=False))
    return 0 if data["summary"]["exact"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
