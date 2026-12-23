"""Screen contiguous Q-head groups on one sealed S31 TND frame per rank.

Never serves a response. Each group sees every original query position and
the single shared KV head. The reference is only used after synchronization.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
from time import perf_counter_ns

import fia77 as prev
from fia77 import (CAPTURE, OWNER, SHAPE, base, prior, require, args_digest,
                   catalog, check_catalog, compare_ids, digest)

HERE = Path(__file__).resolve().parent
PINS = dict(prev.PINS, **{"fia77.py": "8a235cf81ad50999720b4a124692f84ba0c9eba59f7f4b029da4e87f0860b22f"})
WIDTH = {"native": 6, "h3": 3, "h2": 2, "h1": 1}
MODES = tuple(WIDTH)
PLAN = dict(modes=list(MODES), heads=WIDTH, blocks=128, warm=4, reps=64,
            order="rotate surviving modes, including native",
            early_stop="remove a grouped arm after first block with any bit difference or nonfinite",
            scope="S31 step 824 only, 13 requests, 25 rows, shared KV, no service",
            timing="paired blocks, synchronized wall and device, include Q copies and output cat")


def source():
    return sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify():
    prev.verify()
    require(Path(prev.__file__).resolve() == HERE/"fia77.py" and
            prev.source() == PINS["fia77.py"], "reader drift")


def layout(mode):
    require(mode in MODES, "head mode")
    w = WIDTH[mode]
    return [(start, start+w) for start in range(0, 6, w)]


def validate(t, body):
    q, table = body["query"], body["block_table"]
    require(set(body) == set(base.KW) | {"query", "key", "value", "atten_mask", "block_table"}
            and all(body[k] == v for k, v in base.KW.items())
            and tuple(q.shape) == SHAPE and q.dtype == t.bfloat16
            and tuple(table.shape) == (13, 266) and table.dtype == t.int32
            and all(x.device == q.device for x in body.values() if t.is_tensor(x)), "S31 layout")


def groups(body, mode):
    if mode == "native":
        return (body,)
    q = body["query"]
    return tuple(dict(body, query=q[:, a:b, :].contiguous(), num_heads=b-a)
                 for a, b in layout(mode))


def check_groups(t, body, mode):
    """Preflight. Do not retain or reuse these copies for the timed calls."""
    validate(t, body)
    split = groups(body, mode)
    for (a, b), part in zip(layout(mode), split):
        require(part["num_heads"] == b-a and
                (mode == "native" or part["query"].is_contiguous()) and
                all(part[k] is body[k] for k in body if k not in ("query", "num_heads")),
                "head or metadata binding")
    got = t.cat([p["query"].cpu() for p in split], dim=1)
    require(len(split) == len(layout(mode)) and
            t.equal(got.view(t.int16), body["query"].cpu().view(t.int16)), "query changed")


def submit(t, op, body, mode):
    parts = groups(body, mode)
    raw = tuple(op(**part) for part in parts)
    y = raw[0][0] if mode == "native" else t.cat([r[0] for r in raw], dim=1)
    return y, parts, raw


def invoke(t, op, body, mode, live, scores):
    stream = t.npu.current_stream()
    clocks = [(t.npu.Event(enable_timing=True), t.npu.Event(enable_timing=True))
              for _ in range(PLAN["warm"] + PLAN["reps"])]
    held = []
    for i, (start, end) in enumerate(clocks):
        if i == PLAN["warm"]:
            stream.synchronize()
            tic = perf_counter_ns()
        start.record()
        held.append(submit(t, op, body, mode))
        end.record()
    stream.synchronize()
    wall = perf_counter_ns() - tic
    require(t.npu.current_stream() == stream, "stream changed")
    sources = {x.untyped_storage().data_ptr() for x in body.values() if t.is_tensor(x)}
    outputs, stores = [], set()
    for y, parts, raw in held:
        require(len(parts) == len(raw) == len(layout(mode)), "FIA call count")
        for part in parts:
            sources.add(part["query"].untyped_storage().data_ptr())
        tensors = [(r[0], (25, WIDTH[mode], 256)) for r in raw]
        if mode != "native":
            tensors.append((y, SHAPE))
        for score, shape in tensors:
            ptr = score.untyped_storage().data_ptr()
            require(tuple(score.shape) == shape and score.dtype == t.bfloat16
                    and score.device == body["query"].device and ptr not in stores, "score ABI")
            stores.add(ptr)
        outputs.append(y)
    require(sources.isdisjoint(stores), "input alias")
    cpu = t.stack(outputs).cpu().contiguous()
    return dict(mode=mode, heads=layout(mode), fia_calls=len(held)*len(layout(mode)),
                ids=catalog(t, cpu, scores, live),
                ns=[round(a.elapsed_time(b)*1e6) for a, b in clocks], wall_ns=wall)


def rotate(i, active):
    arms = [m for m in MODES if m in active]
    j = i % len(arms)
    return arms[j:] + arms[:j]


def failed(record, scores, reference):
    return any(scores[j]["sha256"] != reference or scores[j]["nonfinite"] for j in record["ids"])


def summarize(blocks, scores, reference):
    require(re.fullmatch(r"[a-f0-9]{64}", reference) and 0 < len(blocks) <= PLAN["blocks"], "scope")
    check_catalog(scores, reference)
    active = set(MODES)
    ids = {m: [] for m in MODES}
    pairs = {m: [] for m in MODES}
    count = PLAN["warm"] + PLAN["reps"]
    for i, block in enumerate(blocks):
        require([r["mode"] for r in block] == rotate(i, active), "arm order")
        for record in block:
            m = record["mode"]
            require(record["heads"] == layout(m) and record["fia_calls"] == count*len(layout(m))
                    and len(record["ids"]) == len(record["ns"]) == count
                    and all(type(x) is int and 0 <= x < len(scores) for x in record["ids"])
                    and all(type(x) is int and x > 0 for x in [*record["ns"], record["wall_ns"]]),
                    "trial")
            ids[m].extend(record["ids"])
            pairs[m].append((record["wall_ns"]/PLAN["reps"],
                             median(record["ns"][PLAN["warm"]:])))
            if m != "native" and failed(record, scores, reference):
                active.remove(m)
        require(len(active) > 1 or i == len(blocks)-1, "late stop")
    require((len(blocks) == PLAN["blocks"] or len(active) == 1) and
            set(sum(ids.values(), [])) == set(range(len(scores))), "partial coverage")
    out = {}
    for m in MODES:
        stats = compare_ids(ids[m], scores, True)
        k = len(pairs[m])
        control = compare_ids(ids["native"][:k*count], scores, True)
        exact = not (stats["different_from_capture"] or stats["nonfinite_calls"])
        stats.update(all_exact=exact, blocks=k, fia_calls=stats["calls"]*len(layout(m)),
                     rejected_block=k-1 if m != "native" and not exact else None,
                     matched_native_differences=control["different_from_capture"],
                     observed_native_variation=control["unique"] > 1,
                     full_screen_exact=exact and k == PLAN["blocks"])
        for j, clock in enumerate(("wall", "device")):
            stats["median_"+clock+"_us"] = median(p[j] for p in pairs[m])/1000
            stats["paired_extra_"+clock+"_us"] = median(
                b[j]-a[j] for a, b in zip(pairs["native"][:k], pairs[m]))/1000
        out[m] = stats
    return dict(arms=out, exact=all(s["all_exact"] for s in out.values()),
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
            and all(isinstance(data[k], str) and data[k] for k in ("torch", "torch_npu")),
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
        for mode in MODES:
            check_groups(t, kw, mode)
        scores, blocks = [], []
        active = set(MODES)
        op = npu.npu_fused_infer_attention_score
        for i in range(PLAN["blocks"]):
            batch = []
            for mode in rotate(i, active):
                item = invoke(t, op, kw, mode, live, scores)
                batch.append(item)
                if mode != "native" and failed(item, scores, reference):
                    active.remove(mode)
            blocks.append(batch)
            if len(active) == 1:
                break
        require(signature() == original and prior.crosscheck(t, kw, load) == count
                and physical(0) == rank+2, "input mutation")
        record = dict(rank=rank, physical=rank+2, logical=0, manifest=pin, owner=m["owner"],
                      role=m["role"], layer=m["layer"], step=m["step"], kv_rows=count,
                      source=source(), sources=PINS, plan=PLAN, args=m["args"], args_sha256=args_digest(),
                      torch=str(t.__version__), torch_npu=str(npu.__version__),
                      reference=reference, blocks=blocks, scores=scores,
                      summary=summarize(blocks,scores,reference))
        audit(record)
        return record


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
