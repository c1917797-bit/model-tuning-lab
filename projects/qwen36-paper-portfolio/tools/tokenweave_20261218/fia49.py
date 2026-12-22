"""Private S31 TND replay. Only arm B requests softmax LSE from the same FIA.
The captured score is a post-run comparator. No selection, model output or
admission decision. No inference about the later S42 frame from this replay.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
from time import perf_counter_ns

import fia37 as prev
from fia37 import base, prior, require, OWNER, CAPTURE

HERE = Path(__file__).resolve().parent
PINS = {**prev.PINS, "fia37.py": "219037bc4ef32b0d68bd6c5395b59a8919bfb3034d81e3e994494e0770c3117f"}
N_BLOCKS, WARM, REPS = 8, 4, 64
ARMS = ("native", "lse")
COLUMNS = ["first", "native_score", "lse_score", "lse_aux",
           "native_device_ns", "lse_device_ns", "native_submit_ns", "lse_submit_ns"]
PLAN = {"api": "torch_npu.npu_fused_infer_attention_score",
        "native": {}, "lse": {"softmax_lse_flag": True},
        "seed": "s49-order-v1", "blocks": N_BLOCKS, "warmup": WARM,
        "measured": REPS, "columns": COLUMNS}
SHAPE = (25, 6, 256)


def source():
    return sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify():
    prev.verify()
    f = Path(prev.__file__).resolve()
    require(f == HERE / "fia37.py" and
            sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == PINS[f.name],
            "fia37 source")


def digest(x):
    return sha256(x.numpy()).hexdigest()


def schedule(block):
    """Shuffle AB/BA independently in each warm-up and measurement stratum."""
    def part(n, label):
        order = sorted(range(n), key=lambda i: sha256(
            f"{PLAN['seed']}/{block}/{label}/{i}".encode()).digest())
        return [i % 2 for i in order]
    return part(WARM, "warm") + part(REPS, "run")


def submit(t, op, body, block):
    require("softmax_lse_flag" not in body, "unexpected override")
    opts = (body, dict(body, softmax_lse_flag=True))
    stream = t.npu.current_stream()
    order = schedule(block)
    clocks = [[(t.npu.Event(enable_timing=True), t.npu.Event(enable_timing=True))
               for _ in ARMS] for _ in order]
    scores, aux, host = [[], []], [], []
    start = perf_counter_ns()
    for first, events in zip(order, clocks):
        elapsed = [0, 0]
        for j in (first, 1-first):
            before, after = events[j]
            before.record()
            tic = perf_counter_ns()
            y, extra = op(**opts[j])
            elapsed[j] = perf_counter_ns() - tic
            after.record()
            scores[j].append(y)
            if j:
                aux.append(extra)
        host.append(elapsed)
    stream.synchronize()
    wall = perf_counter_ns() - start
    require(stream == t.npu.current_stream(), "stream changed")
    device = body["query"].device
    outputs = scores[0] + scores[1]
    require(all(t.is_tensor(y) and tuple(y.shape) == SHAPE and y.dtype == t.bfloat16
                and y.device == device for y in outputs), "score ABI")
    tensors = outputs + [x for x in aux if t.is_tensor(x) and x.numel()]
    ptrs = {x.untyped_storage().data_ptr() for x in tensors}
    inputs = {x.untyped_storage().data_ptr() for x in body.values() if t.is_tensor(x)}
    require(len(ptrs) == len(tensors) and ptrs.isdisjoint(inputs), "output alias")
    times = [[round(a.elapsed_time(b)*1_000_000) for a,b in ev] for ev in clocks]
    # No D2H transfer or validation inside either measured call.
    values = [t.stack(ys).cpu().contiguous() for ys in scores]
    if all(t.is_tensor(x) and x.device == device and x.dtype == t.float32
           and x.numel() == 25*6 and x.shape == aux[0].shape for x in aux):
        extra = t.stack(aux).cpu().contiguous()
        abi = list(aux[0].shape)
    else:
        # A silently ignored flag or a placeholder must never count as a hit.
        extra, abi = None, None
    return order, values, extra, abi, times, host, wall


def catalog(t, series, store, live=None):
    """Only hashes, word counts and finiteness leave this process."""
    ids = {x["sha256"]: i for i, x in enumerate(store)}
    bad = (~t.isfinite(series)).flatten(1).sum(1).tolist()
    if live is not None:
        bits = series.view(t.int16)
        rows = (bits != live.view(t.int16)).sum((-2, -1)).tolist()
    else:
        bits = series.view(t.int32)
    result = []
    for i, x in enumerate(bits):
        key = digest(x)
        if key not in ids:
            ids[key] = len(store)
            entry = dict(sha256=key, nonfinite=bad[i])
            if live is not None:
                entry["rows"] = rows[i]
            store.append(entry)
        result.append(ids[key])
    return result


def block_record(t, op, body, live, block, scores, lses):
    order, ys, aux, abi, device, host, wall = submit(t, op, body, block)
    a, b = [catalog(t, x, scores, live) for x in ys]
    z = catalog(t, aux, lses) if aux is not None else [-1]*len(order)
    rows = [[first, a[i], b[i], z[i], *device[i], *host[i]] for i, first in enumerate(order)]
    return dict(block=block, lse_shape=abi, synchronized_wall_ns=wall, trials=rows)


def check_catalog(items, reference=None):
    require(len({x["sha256"] for x in items}) == len(items), "duplicate output")
    for x in items:
        require(re.fullmatch(r"[a-f0-9]{64}", x["sha256"]) and
                type(x["nonfinite"]) is int and
                0 <= x["nonfinite"] <= (25*6*256 if reference else 25*6), "output metadata")
        if reference:
            rows = x["rows"]
            require(len(rows) == 25 and all(type(n) is int and 0 <= n <= 6*256 for n in rows)
                    and (sum(rows) == 0) == (reference == x["sha256"])
                    and x["nonfinite"] <= sum(rows), "reference or row counts")


def timing(trials):
    ans = dict(pairs=len(trials), different_scores=sum(x[1] != x[2] for x in trials))
    for k, kind in ((4, "device"), (6, "host_submit")):
        ans[kind] = dict(native_us=median(x[k] for x in trials)/1000,
                         lse_us=median(x[k+1] for x in trials)/1000,
                         paired_extra_us=median(x[k+1]-x[k] for x in trials)/1000)
    return ans


def compare_ids(ids, values, scores):
    stats = dict(calls=len(ids), unique=len(set(ids)),
                 different_from_first=sum(i != ids[0] for i in ids),
                 consecutive_changes=sum(a != b for a,b in zip(ids, ids[1:])),
                 nonfinite_calls=sum(values[i]["nonfinite"] > 0 for i in ids),
                 nonfinite_words=sum(values[i]["nonfinite"] for i in ids))
    if scores:
        changes = [values[i]["rows"] for i in ids]
        rows = [sum(col) for col in zip(*changes)]
        stats.update(different_from_capture=sum(any(x) for x in changes),
                     changed_words=sum(rows), changed_rows=rows,
                     changed_slot11=sum(rows[22:24]))
    return stats


def summarize(blocks, scores, lses, reference):
    require(re.fullmatch(r"[a-f0-9]{64}", reference), "reference")
    check_catalog(scores, reference)
    check_catalog(lses)
    require([b["block"] for b in blocks] == list(range(N_BLOCKS)), "block coverage")
    all_rows, measured, costs, shapes = [], [], [], set()
    for block in blocks:
        trials = block["trials"]
        wall = block["synchronized_wall_ns"]
        require(type(wall) is int and wall > 0 and len(trials) == WARM+REPS, "trials or wall")
        shape = block["lse_shape"]
        if shape is not None:
            total = 1
            for n in shape:
                require(type(n) is int and n > 0, "LSE dimension")
                total *= n
            require(total == 150, "LSE count")
            shapes.add(tuple(shape))
        for first, row in zip(schedule(block["block"]), trials):
            require(len(row) == len(COLUMNS) and all(type(x) is int for x in row) and
                    row[0] == first and all(0 <= n < len(scores) for n in row[1:3])
                    and ((0 <= row[3] < len(lses)) if shape is not None else row[3] == -1)
                    and all(n > 0 for n in row[4:]), "trial payload")
        require(wall >= sum(x[6]+x[7] for x in trials), "submit wall")
        all_rows.extend(trials)
        measured.extend(trials[WARM:])
        costs.append(timing(trials[WARM:]))
    require({n for x in all_rows for n in x[1:3]} == set(range(len(scores))) and
            {x[3] for x in all_rows if x[3] >= 0} == set(range(len(lses))), "unreferenced data")

    def cohort(rows):
        result = {arm: compare_ids([x[i] for x in rows], scores, True)
                  for i, arm in enumerate(ARMS, 1)}
        extra = [x[3] for x in rows if x[3] >= 0]
        result["aux"] = compare_ids(extra, lses, False) if extra else None
        result["missing_aux"] = len(rows)-len(extra)
        result["different_pairs"] = sum(x[1] != x[2] for x in rows)
        return result

    total = cohort(all_rows)
    exact = (not total["missing_aux"] and len(shapes) == 1 and
             not total["aux"]["nonfinite_calls"] and total["aux"]["unique"] == 1 and
             all(not total[k]["different_from_capture"] for k in ARMS))
    return dict(exact=exact, calls=2*len(all_rows), all_calls=total, measured=cohort(measured),
                timing=timing(measured), block_costs=costs,
                order_costs={arm+"_first": timing([x for x in measured if x[0] == j])
                             for j, arm in enumerate(ARMS)},
                synchronized_wall_ns=sum(b["synchronized_wall_ns"] for b in blocks),
                formal=False, numerical_approval=False, fix_proven=False)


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
    result = summarize(data["blocks"], data["scores"], data["lses"], data["reference"])
    require(result == data["summary"], "recomputed result")
    return result


def args_digest():
    return sha256(json.dumps(base.KW, sort_keys=True).encode()).hexdigest()


def run(rank, directory, pin):
    verify()
    require(rank in range(4) and pin == CAPTURE[rank], "unexpected capture")
    m, load = base.get_source(directory, pin, rank)
    require(m["owner"] == OWNER and m["role"] == "Aobs", "wrong owner")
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
                tuple(k.stride()) == tuple(v.stride()) == (2*base.PART, 256, 1) and
                tuple(table.shape) == (13, 266) and table.dtype == t.int32, "live KV")
        require(tuple(live.shape) == SHAPE and live.dtype == t.bfloat16
                and bool(t.isfinite(live).all()), "reference ABI")
        reference = digest(live.contiguous().view(t.int16))
        require(reference == m["files"]["score.bin"]["sha256"], "reference hash")

        def signature():
            for key, part in (("query","q.bin"), ("atten_mask","mask.bin"), ("block_table","table.bin")):
                x = kw[key] if key != "block_table" else table[:13,:260]
                require(digest(x.cpu().contiguous().view(t.uint8)) == m["files"][part]["sha256"],
                        "input bytes " + key)
            require(all(kw[key] == val for key, val in m["args"].items()), "original args")
            return {k: (x._version, x.data_ptr()) for k,x in kw.items() if t.is_tensor(x)}

        original = signature()
        count = prior.crosscheck(t, kw, load)
        scores, lses, blocks = [], [], []
        op = npu.npu_fused_infer_attention_score
        for i in range(N_BLOCKS):
            blocks.append(block_record(t, op, kw, live, i, scores, lses))
        require(signature() == original and prior.crosscheck(t, kw, load) == count
                and physical(0) == rank+2, "input mutation")
        record = dict(rank=rank, physical=rank+2, logical=0, manifest=pin, owner=m["owner"],
                      role=m["role"], layer=m["layer"], step=m["step"], kv_rows=count,
                      source=source(), sources=PINS, plan=PLAN, args=m["args"], args_sha256=args_digest(),
                      torch=str(t.__version__), torch_npu=str(npu.__version__),
                      reference=reference, blocks=blocks, scores=scores, lses=lses,
                      summary=summarize(blocks, scores, lses, reference),
                      scope="S31 only. Device events and host submission exclude copies and checks. "
                            "Block wall includes warmup, events and final stream sync. No model feedback.")
        audit(record)
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, choices=range(4))
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("pin", nargs="?")
    parser.add_argument("--audit", type=Path)
    try:
        args = parser.parse_args()
        fields = args.rank, args.directory, args.pin
        if args.audit:
            if any(x is not None for x in fields):
                parser.error("--audit takes only the sealed replay")
            require(args.audit.is_file() and not args.audit.is_symlink(), "invalid receipt")
            result = audit(json.loads(args.audit.read_bytes()))
            status = 0  # Successful recheck also reproduces a strict failure.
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
