"""Isolate the installed batch-invariant FIA on the sealed, intact TP4 inputs.

No global invariance mode. Each process owns only the matching physical rank.
Never feed an experimental result to a service. A word difference rejects.
"""
from hashlib import sha256
import argparse
import json
from pathlib import Path
import replay31 as base
import stability31 as prior
from replay31 import require

PINS = {
    "replay31": "b89d37cafc31137543f6f3d7bee7242f1e996cdf3d482c5a7aa5ba184ca8f937",
    "stability31": "c71554a9668487f8a247570a15b525d0097c45d5b92c065d22213541f42c587d",
    "batch_invariant_ops": "a617453836682a8cac8e5aefe4653e5561591c835a21725063f65ed53b417eb5",
    "batch_invariant_ops_lib": "7a013e03bd8665cdd9339bfca0b584d1815ce2b3a38712758d0c0ce229f1bdf9",
}
NAME = "npu_fused_infer_attention_score_batch_invariant"
MANIFESTS = [
    "7a9636919af22d358ff6273e9785d00a7634146e7dddaefa3674ebe9f818ca39",
    "0108f52c64f7c77011aebda7adbc7eaaf42114f46bf755281d3e921ca75ba399",
    "aa847f0c00b4b113b0773012d6846eb692eb35b6e44786f2839b41b46f3cf7f6",
    "49022f62baa3e1113bcd7a307dcdb3723cf1f004b534699a450ac23c449fa3ef"
]
OWNER = "tw29-capturea31.v30Wh9aW"


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def verdict(initial, series, swap):
    if set(initial) != {"native_live","native_candidate","candidate_live","native_repeat"}:
        return "incomplete"
    if any(v["count"] for v in initial.values()):
        return "first_pass_rejected"
    if len(series) != 4 or [v["layout"] for v in series] != list(prior.LAYOUTS):
        return "incomplete"
    for row in series:
        if row["changed_vs_live"] or row["unique"] != 1 or row["different_calls"]:
            return "repeat_rejected"
    if set(swap) != {"native_to_live","native_to_candidate","candidate_to_live"}:
        return "incomplete"
    if any(v["count"] for v in swap.values()):
        return "swap_rejected"
    return "probe_only_pass"


def checked(t, op, kw):
    result = op(**kw)[0]
    require(tuple(result.shape) == (25, 6, 256) and result.dtype == t.bfloat16
            and result.device == kw["query"].device, "FIA result")
    value = result.contiguous().cpu()
    require(bool(t.isfinite(value).all()), "nonfinite")
    return value


def compare(t, x, y):
    require(x.dtype == y.dtype == t.bfloat16 and x.shape == y.shape, "ABI")
    return base.delta(t, x.contiguous(), y.contiguous())


def run(rank, directory):
    pin = MANIFESTS[rank]
    m, load = base.get_source(directory, pin, rank)
    require(m["owner"] == OWNER and m["role"] == "Aobs", "wrong capture")
    import torch as t
    import torch_npu as npu
    import batch_invariant_ops as bi
    import batch_invariant_ops_lib as lib
    from tw_capture import physical
    require(all(digest(mod.__file__) == PINS[mod.__name__] for mod in (base, prior, bi, lib)),
            "changed runtime")
    t.set_num_threads(1)
    t.npu.set_device(0)
    require(physical(0) == rank+2 and t.npu.device_count() == 1, "device mapping")
    native = npu.npu_fused_infer_attention_score
    candidate = getattr(t.ops.batch_invariant_ops, NAME)
    schema = str(candidate.default._schema)
    require(schema.startswith("batch_invariant_ops::"+NAME+"(") and native is not candidate,
            "wrong kernel")
    with t.no_grad():
        kw, _, live = base.inputs(t, m, load)
        k, v, table = [kw[key] for key in ("key","value","block_table")]
        require(k.untyped_storage().data_ptr() == v.untyped_storage().data_ptr()
                and k.storage_offset() == 0 and v.storage_offset() == base.PART and
                tuple(k.stride()) == tuple(v.stride()) == (2*base.PART,256,1), "K/V view")
        def versions():
            return [(x.data_ptr(),x._version) for x in kw.values() if t.is_tensor(x)]
        count = prior.crosscheck(t,kw,load)
        before = versions()
        a = checked(t,native,kw)
        b = checked(t,candidate,kw)
        again = checked(t,native,kw)
        require(versions() == before, "mutated input")
        first = dict(native_live=compare(t,a,live), candidate_live=compare(t,b,live),
                     native_repeat=compare(t,a,again), native_candidate=compare(t,a,b))
        series, swapped = [], {}
        if not any(row["count"] for row in first.values()):
            pages = len(k)
            both = k.as_strided((pages,2*base.PART),(2*base.PART,1))
            clean = both.clone()
            ids = table[:13,:260].cpu().long()
            for mode in prior.LAYOUTS:
                to = prior.plan(pages,mode)
                inv = [0]*pages
                for i,j in enumerate(to):
                    inv[j] = i
                mapped = t.tensor(to,dtype=t.long,device="cpu")[ids]
                both.copy_(clean.index_select(0,t.tensor(inv,device=k.device,dtype=t.long)))
                table[:13,:260].copy_(mapped.to(t.int32))
                require(prior.crosscheck(t,kw,load) == count, "logical K/V")
                before = versions()
                row = prior.sweep(t,candidate,kw,live)
                require(versions() == before, "input mutation")
                series.append(dict(layout=mode, **row))
            if not any(row["changed_vs_live"] for row in series):
                order = list(range(13))
                order[7],order[9] = order[9],order[7]
                rows,widths = base.schedule(order)
                require(widths == base.KW["actual_seq_lengths"] and
                        [base.LENGTHS[i] for i in order] == base.LENGTHS, "equal-length control")
                q = kw["query"]
                q.copy_(q.index_select(0,t.tensor(rows, device=q.device,dtype=t.long)))
                table.copy_(table.index_select(0,t.tensor(order,device=q.device,dtype=t.long)))
                before = versions()
                inverse = t.tensor(rows,device="cpu",dtype=t.long)
                ax = checked(t,native,kw).index_select(0,inverse)
                bx = checked(t,candidate,kw).index_select(0,inverse)
                require(versions() == before, "swap mutation")
                swapped = dict(native_to_live=compare(t,ax,live),
                               native_to_candidate=compare(t,ax,bx),candidate_to_live=compare(t,bx,live))
        return dict(rank=rank,physical=physical(0),manifest=pin,owner=OWNER,
                    source=digest(__file__),pins=PINS,schema=sha256(schema.encode()).hexdigest(),
                    words=live.numel(),kv_rows=count,first=first,series=series,swap=swapped,
                    verdict=verdict(first,series,swapped),formal=False,acceptance=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--rank", type=int, required=True, choices=range(4))
    cli.add_argument("directory",type=Path)
    opt = cli.parse_args()
    result = run(opt.rank,opt.directory)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    raise SystemExit(0 if result["verdict"]=="probe_only_pass" else 2)
