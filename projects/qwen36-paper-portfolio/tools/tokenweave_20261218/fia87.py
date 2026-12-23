"""S87. Native FIA v1 versus v2 for the same sealed S31 pure-decode frame.

A per-rank falsification screen only. Neither arm consults the captured answer
before the synchronized block finishes. No graph, model or inference service.
"""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
from statistics import median
from time import perf_counter_ns

import fia84 as prev
from fia84 import (CAPTURE, OWNER, SHAPE, base, prior, require, args_digest,
                   catalog, check_catalog, compare_ids, digest, validate, failed)

HERE = Path(__file__).resolve().parent
PINS = dict(prev.PINS, **{"fia84.py": "2288cd7850acaf7942222f1de76d83b44c24e6bf6476529d2b5d6b14caf32896"})
API = {"native": "npu_fused_infer_attention_score", "v2": "npu_fused_infer_attention_score_v2"}
MODES = tuple(API)
TENSORS = ("query", "key", "value", "atten_mask", "block_table")
PACKAGE = "2.10.0.post7"


def translate(kw):
    # No-sink, paged TND mapping from attention_prefill_20261218/fia_v2_probe.py.
    return dict(query=kw["query"], key=kw["key"], value=kw["value"],
                atten_mask=kw["atten_mask"], block_table=kw["block_table"],
                actual_seq_qlen=kw["actual_seq_lengths"],
                actual_seq_kvlen=kw["actual_seq_lengths_kv"], block_size=kw["block_size"],
                num_query_heads=kw["num_heads"], num_key_value_heads=kw["num_key_value_heads"],
                softmax_scale=kw["scale"], input_layout=kw["input_layout"],
                sparse_mode=kw["sparse_mode"], inner_precise=0,
                pre_tokens=2147483647, next_tokens=2147483647,
                learnable_sink=None, return_softmax_lse=False)


def options(body):
    return {k: v for k, v in body.items() if k not in TENSORS}


V2 = options(translate(dict(base.KW, **dict.fromkeys(TENSORS))))
PLAN = dict(modes=list(MODES), api=API, v2=V2, package=PACKAGE,
            blocks=128, warm=4, reps=64, order="AB BA BA AB",
            early_stop="finish both arms then stop on first v2 difference or nonfinite",
            scope="S31 step 824 only, 13 requests, 25 rows, shared KV, no service",
            timing="paired block ratios, synchronized wall and device, one functional call",
            limit=1.05)


def source():
    return sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify():
    prev.verify()
    require(Path(prev.__file__).resolve() == HERE/"fia84.py" and
            prev.source() == PINS["fia84.py"], "reader drift")


def bind(npu):
    ops = {m: getattr(npu, name) for m, name in API.items()}
    require(all(callable(op) for op in ops.values()) and ops["native"] is not ops["v2"],
            "missing or aliased FIA")
    return ops


def order(i):
    return ["native", "v2"] if i % 4 in (0, 3) else ["v2", "native"]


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
    return dict(mode=mode, api=API[mode], options=kwargs, fia_calls=len(held),
                ids=catalog(t, cpu, scores, live),
                ns=[round(a.elapsed_time(b)*1e6) for a, b in clocks], wall_ns=wall)


def summarize(blocks, scores, reference):
    require(re.fullmatch(r"[a-f0-9]{64}", reference) and 0 < len(blocks) <= PLAN["blocks"], "scope")
    check_catalog(scores, reference)
    stopped = False
    ids = {m: [] for m in MODES}
    pairs = {m: [] for m in MODES}
    count = PLAN["warm"] + PLAN["reps"]
    for i, block in enumerate(blocks):
        require(not stopped and [r["mode"] for r in block] == order(i), "arm order")
        for record in block:
            m = record["mode"]
            require(record["api"] == API[m] and record["options"] == (base.KW if m == "native" else V2) and
                    type(record["fia_calls"]) is int and record["fia_calls"] == count
                    and len(record["ids"]) == len(record["ns"]) == count
                    and all(type(x) is int and 0 <= x < len(scores) for x in record["ids"])
                    and all(type(x) is int and x > 0 for x in [*record["ns"], record["wall_ns"]]),
                    "trial")
            ids[m].extend(record["ids"])
            pairs[m].append((record["wall_ns"]/PLAN["reps"],
                             median(record["ns"][PLAN["warm"]:])))
            if m != "native" and failed(record, scores, reference):
                stopped = True
    require((len(blocks) == PLAN["blocks"] or stopped) and
            set(sum(ids.values(), [])) == set(range(len(scores))), "partial coverage")
    out = {}
    for m in MODES:
        stats = compare_ids(ids[m], scores, True)
        k = len(pairs[m])
        control = compare_ids(ids["native"][:k*count], scores, True)
        exact = not (stats["different_from_capture"] or stats["nonfinite_calls"])
        stats.update(all_exact=exact, blocks=k, fia_calls=stats["calls"],
                     rejected_block=k-1 if m != "native" and not exact else None,
                     matched_native_differences=control["different_from_capture"],
                     observed_native_variation=control["unique"] > 1,
                     full_screen_exact=exact and k == PLAN["blocks"])
        for j, clock in enumerate(("wall", "device")):
            stats["median_"+clock+"_us"] = median(p[j] for p in pairs[m])/1000
            stats["paired_extra_"+clock+"_us"] = median(
                b[j]-a[j] for a, b in zip(pairs["native"][:k], pairs[m]))/1000
            stats["paired_"+clock+"_ratio"] = median(
                b[j]/a[j] for a, b in zip(pairs["native"][:k], pairs[m]))
        out[m] = stats
    control, candidate = out["native"], out["v2"]
    variation = (control["unique"] > 1 and not control["nonfinite_calls"] and
                 control["calls"] > control["different_from_capture"] > 0)
    near = all(candidate["paired_"+clock+"_ratio"] <= PLAN["limit"]
               for clock in ("wall", "device"))
    return dict(arms=out, exact=candidate["full_screen_exact"] and variation and near,
                native_drift_reproduced=variation, within_budget=near,
                formal=False, numerical_gate_passed=False, throughput_claim=False,
                drift_resolved=False)


def audit(data):
    verify()
    r = data["rank"]
    require(type(r) is int and r in range(4) and data["physical"] == r+2 and data["logical"] == 0
            and data["owner"] == OWNER and data["manifest"] == CAPTURE[r]
            and data["layer"] == 3 and data["step"] == 824 and data["role"] == "Aobs"
            and data["kv_rows"] == 2*sum(base.LENGTHS), "capture binding")
    require(data["source"] == source() and data["sources"] == PINS and data["plan"] == PLAN
            and data["args"] == base.KW and data["args_sha256"] == args_digest()
            and data["torch"].split("+")[0] == "2.10.0" and data["package"] == PACKAGE
            and data["torch_npu"].split("+")[0] == PACKAGE,
            "execution binding")
    result = summarize(data["blocks"], data["scores"], data["reference"])
    require(result == data["summary"], "recomputed result")
    return result


def capture(rank, directory, pin):
    verify()
    require(type(rank) is int and rank in range(4) and pin == CAPTURE[rank], "unexpected capture")
    m, load = base.get_source(directory, pin, rank)
    require(m["owner"] == OWNER and m["role"] == "Aobs", "wrong owner")
    return m, load


def run(rank, directory, pin):
    m, load = capture(rank, directory, pin)
    import torch as t
    import torch_npu as npu
    from tw_capture import physical
    package = version("torch-npu")
    require(package == PACKAGE and str(npu.__version__).split("+")[0] == PACKAGE
            and str(t.__version__).split("+")[0] == "2.10.0", "runtime version")
    ops = bind(npu)
    t.set_num_threads(1)
    t.npu.set_device(0)
    require(physical(0) == rank+2 and t.npu.device_count() == 1, "physical mapping")
    with t.no_grad():
        kw, _, live = base.inputs(t, m, load)
        k, v, table = (kw[key] for key in ("key", "value", "block_table"))
        require(k.untyped_storage().data_ptr() == v.untyped_storage().data_ptr() and
                k.storage_offset() == 0 and v.storage_offset() == base.PART and
                tuple(k.stride()) == tuple(v.stride()) == (2*base.PART, 256, 1), "live KV")
        require(tuple(live.shape) == SHAPE and live.dtype == t.bfloat16
                and bool(t.isfinite(live).all()), "reference ABI")
        reference = digest(live.contiguous().view(t.int16))
        require(reference == m["files"]["score.bin"]["sha256"], "reference hash")

        def signature():
            for key, part in (("query","q.bin"), ("atten_mask","mask.bin"), ("block_table","table.bin")):
                x = kw[key] if key != "block_table" else table[:13,:260]
                require(digest(x.cpu().contiguous().view(t.uint8)) == m["files"][part]["sha256"],
                        "input bytes " + key)
            validate(t, kw)
            return {k: (x._version, x.data_ptr()) for k,x in kw.items() if t.is_tensor(x)}

        original = signature()
        count = prior.crosscheck(t, kw, load)
        scores, blocks = [], []
        for i in range(PLAN["blocks"]):
            batch = [invoke(t, ops, kw, mode, live, scores) for mode in order(i)]
            blocks.append(batch)
            if failed(next(row for row in batch if row["mode"] == "v2"), scores, reference):
                break
        require(signature() == original and prior.crosscheck(t, kw, load) == count
                and physical(0) == rank+2, "input mutation")
        record = dict(rank=rank, physical=rank+2, logical=0, manifest=pin, owner=m["owner"],
                      role=m["role"], layer=m["layer"], step=m["step"], kv_rows=count,
                      source=source(), sources=PINS, plan=PLAN, args=m["args"], args_sha256=args_digest(),
                      torch=str(t.__version__), torch_npu=str(npu.__version__), package=package,
                      reference=reference, blocks=blocks, scores=scores,
                      summary=summarize(blocks,scores,reference))
        return round_trip(record)


def round_trip(record):
    encoded = json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":"))
    result = json.loads(encoded)
    require(result == record, "JSON round trip")
    audit(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, choices=range(4))
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("pin", nargs="?")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--audit", type=Path)
    group.add_argument("--inspect", nargs="?", const="-", metavar="RECEIPT")
    try:
        args = parser.parse_args()
        fields = args.rank, args.directory, args.pin
        status = 0
        if args.inspect == "-":
            if any(x is not None for x in fields):
                parser.error("--inspect takes no run arguments")
            verify()
            result = dict(source=source(), sources=PINS, plan=PLAN, owner=OWNER, captures=CAPTURE)
        elif args.audit or args.inspect is not None:
            if any(x is not None for x in fields):
                parser.error("recheck takes only the sealed replay")
            path = args.audit or Path(args.inspect)
            require(path.is_file() and not path.is_symlink(), "invalid receipt")
            result = audit(json.loads(path.read_bytes()))
        else:
            if any(x is None for x in fields):
                parser.error("--rank, directory and pin required")
            result = run(*fields)
            status = 0 if result["summary"]["exact"] else 2
    except SystemExit as exc:
        raise SystemExit(1 if exc.code else 0)
    print(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")))
    raise SystemExit(status)


if __name__ == "__main__":
    main()
