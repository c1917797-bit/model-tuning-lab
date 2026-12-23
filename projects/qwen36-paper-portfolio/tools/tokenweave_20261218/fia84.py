"""S84. Fold contiguous Q heads into the sequence dimension of native FIA.

An offline S31 screen, never a service. Precompute only shape-dependent
indices and lengths. Every timed call reads the original Q and page table,
uses the original K/V cache, and restores exactly the original TND order.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
from time import perf_counter_ns

import fia82 as prev
from fia82 import (CAPTURE, OWNER, SHAPE, base, prior, require, args_digest,
                   catalog, check_catalog, compare_ids, digest, validate, failed)

HERE = Path(__file__).resolve().parent
PINS = dict(prev.PINS, **{"fia82.py": "474eafe68210a909762a3b6a0f27285e75efbd9e7aab59b4bb92cf1741ea7035"})
WIDTH = {"native": 6, "head6": 6, "request6": 6, "head3": 3, "request3": 3,
         "head2": 2, "request2": 2}
MODES = tuple(WIDTH)


def layout(mode):
    require(mode in MODES, "fold mode")
    w = WIDTH[mode]
    return [[start, start+w] for start in range(0, 6, w)]


def describe(mode):
    """Every original (row, head) occurs once across the calls, with its causal endpoint."""
    bounds = layout(mode)
    if mode == "native":
        return dict(heads=bounds, q_heads=6, rows=25, slots=13, table_bytes=0)
    w = WIDTH[mode]
    ends = base.KW["actual_seq_lengths"]
    lengths = base.KW["actual_seq_lengths_kv"]
    starts = [0]+ends[:-1]
    require(len(ends) == len(lengths) == 13 and ends == list(range(2, 25, 2))+[25]
            and base.KW["num_key_value_heads"] == 1, "TND geometry")
    pairs = ([(s, h) for h in range(w) for s in range(13)] if mode.startswith("head")
             else [(s, h) for s in range(13) for h in range(w)])
    table, query_ends, kv, indices = [], [], [], []
    for s, h in pairs:
        table.append(s)
        a, b = starts[s], ends[s]
        kv.append(lengths[s])
        query_ends.append(len(indices)+b-a)
        for row in range(a, b):
            require(kv[-1]-query_ends[-1]+len(indices) == lengths[s]-b+row,
                    "causal endpoint")
            indices.append(row*6+h)
    calls = [[i+a for i in indices] for a, _ in bounds]
    flat = [i for group in calls for i in group]
    require(sorted(flat) == list(range(150)) and len(table) == 13*w
            and query_ends[-1] == 25*w and max(kv) <= 266*128, "fold coverage")
    restore = [0]*150
    for packed, original in enumerate(flat):
        restore[original] = packed
    return dict(heads=bounds, q_heads=1, rows=25*w, slots=13*w, table_bytes=13*w*266*4,
                table=table, ends=query_ends, kv=kv, calls=calls, restore=restore)


def geometry(mode):
    spec = describe(mode)
    pin = sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return dict(pin=pin, **{k: spec[k] for k in ("heads","q_heads","rows","slots","table_bytes")})


PLAN = dict(modes=list(MODES), geometry={m: geometry(m) for m in MODES},
            blocks=128, warm=4, reps=64, order="rotate surviving modes, including native",
            early_stop="remove a folded arm after first block with any bit difference or nonfinite",
            scope="S31 step 824 only, 13 requests, 25 rows, shared KV, no service",
            timing="paired blocks, synchronized wall and device, include Q and table packing, FIA and restore",
            excluded="static length and index construction for this exact geometry")


def source():
    return sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify():
    prev.verify()
    require(Path(prev.__file__).resolve() == HERE/"fia82.py" and
            prev.source() == PINS["fia82.py"], "reader drift")


def prepare(t, body, mode):
    validate(t, body)
    spec = describe(mode)
    if mode == "native":
        return spec
    def index(values):
        return t.tensor(values, dtype=t.long, device=body["query"].device)
    return dict(spec, page_rows=index(spec["table"]), gather=[index(v) for v in spec["calls"]],
                undo=index(spec["restore"]))


def pack(body, spec):
    if spec["q_heads"] == 6:
        return (body,)
    # Repeat only the page *indices* once per trial, shared across calls.
    table = body["block_table"].index_select(0, spec["page_rows"])
    q = body["query"].reshape(150, 1, 256)
    return tuple(dict(body, query=q.index_select(0, ids), num_heads=1, block_table=table,
                      actual_seq_lengths=spec["ends"], actual_seq_lengths_kv=spec["kv"])
                 for ids in spec["gather"])


def restore(t, outputs, spec):
    if spec["q_heads"] == 6:
        return outputs[0]
    value = outputs[0] if len(outputs) == 1 else t.cat(outputs, dim=0)
    return value.index_select(0, spec["undo"]).reshape(SHAPE)


def check_groups(t, body, mode, spec):
    """Audit the actual gather, every table column, sequence bounds and inverse."""
    validate(t, body)
    expected = describe(mode)
    require(all(spec[k] == v for k, v in expected.items()), "geometry drift")
    parts = pack(body, spec)
    require(len(parts) == len(layout(mode)), "FIA count")
    if mode == "native":
        require(parts[0] is body, "native replacement")
        return
    q = body["query"].cpu().contiguous().view(t.int16)
    table = body["block_table"].cpu()[expected["table"]]
    for part, ids in zip(parts, expected["calls"]):
        query, block = part["query"], part["block_table"]
        require(tuple(query.shape) == (expected["rows"], 1, 256)
                and query.is_contiguous() and query.dtype == t.bfloat16
                and t.equal(query.cpu().view(t.int16), q.reshape(150, 1, 256)[ids]),
                "Q row or head order")
        require(block.is_contiguous() and block.dtype == t.int32 and t.equal(block.cpu(), table)
                and block.numel()*block.element_size() == expected["table_bytes"] <= 82992,
                "page row binding")
        require(part["num_heads"] == 1 and part["actual_seq_lengths"] == expected["ends"]
                and part["actual_seq_lengths_kv"] == expected["kv"]
                and all(part[k] is body[k] for k in body if k not in
                        {"query","block_table","actual_seq_lengths","actual_seq_lengths_kv","num_heads"}),
                "metadata or KV binding")
    y = restore(t, [part["query"] for part in parts], spec)
    require(t.equal(y.cpu().view(t.int16), q), "inverse layout")


def submit(t, op, body, spec):
    parts = pack(body, spec)
    raw = tuple(op(**part) for part in parts)
    y = restore(t, [r[0] for r in raw], spec)
    return y, parts, raw


def invoke(t, op, body, mode, spec, live, scores):
    stream = t.npu.current_stream()
    clocks = [(t.npu.Event(enable_timing=True), t.npu.Event(enable_timing=True))
              for _ in range(PLAN["warm"] + PLAN["reps"])]
    held = []
    for i, (start, end) in enumerate(clocks):
        if i == PLAN["warm"]:
            stream.synchronize()
            tic = perf_counter_ns()
        start.record()
        held.append(submit(t, op, body, spec))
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
            sources.add(part["block_table"].untyped_storage().data_ptr())
        tensors = [(r[0], (spec["rows"], spec["q_heads"], 256)) for r in raw]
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
    return dict(mode=mode, geometry=geometry(mode), fia_calls=len(held)*len(layout(mode)),
                ids=catalog(t, cpu, scores, live),
                ns=[round(a.elapsed_time(b)*1e6) for a, b in clocks], wall_ns=wall)


def rotate(i, active):
    arms = [m for m in MODES if m in active]
    j = i % len(arms)
    return arms[j:] + arms[:j]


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
            require(record["geometry"] == PLAN["geometry"][m] and
                    type(record["fia_calls"]) is int and record["fia_calls"] == count*len(layout(m))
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
        specs = {mode: prepare(t, kw, mode) for mode in MODES}
        for mode in MODES:
            check_groups(t, kw, mode, specs[mode])
        scores, blocks = [], []
        active = set(MODES)
        op = npu.npu_fused_infer_attention_score
        for i in range(PLAN["blocks"]):
            batch = []
            for mode in rotate(i, active):
                item = invoke(t, op, kw, mode, specs[mode], live, scores)
                batch.append(item)
                if mode != "native" and failed(item, scores, reference):
                    active.remove(mode)
            blocks.append(batch)
            if len(active) == 1:
                break
        for mode in MODES:
            check_groups(t, kw, mode, specs[mode])
        require(signature() == original and prior.crosscheck(t, kw, load) == count
                and physical(0) == rank+2, "input mutation")
        record = dict(rank=rank, physical=rank+2, logical=0, manifest=pin, owner=m["owner"],
                      role=m["role"], layer=m["layer"], step=m["step"], kv_rows=count,
                      source=source(), sources=PINS, plan=PLAN, args=m["args"], args_sha256=args_digest(),
                      torch=str(t.__version__), torch_npu=str(npu.__version__),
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
