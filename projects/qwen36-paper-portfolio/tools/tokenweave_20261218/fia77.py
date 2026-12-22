"""S77. Full real FIA batch with extra, discard-only query positions.

Falsification only. Never produce a response. Real queries retain batch order,
KV pages and right-aligned causal endpoints. No new KV write or sampler row.
The two tail policies below are diagnostic adaptations, not XY-Serve kernels.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import fia75 as prev
from fia75 import (CAPTURE, OWNER, SHAPE, base, prior, require, args_digest,
                   catalog, check_catalog, compare_ids, digest)

HERE = Path(__file__).resolve().parent
PINS = dict(prev.PINS, **{"fia75.py":"048bf0908fc77bfd94ae3ceeb7f796d77402ae9b5dcbf87297a5b90062b08e2a"})
MODES = ("native","left","suffix1","suffix3","suffix7")
PLAN = dict(modes=list(MODES), blocks=128, warm=4, reps=64, order="rotating",
            early_stop="reject an arm on its first nonidentical or nonfinite block",
            scope="S31 only, all 25 real rows, one full FIA per trial, no assembly timing")


def source():
    return sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify():
    prev.verify()
    require(Path(prev.__file__).resolve()==HERE/"fia75.py" and prev.source()==PINS["fia75.py"],
            "reader drift")


def layout(mode,ends,kv):
    require(mode in MODES and len(ends)==len(kv)>=2 and ends[-1]-ends[-2]==1
            and all(b-a==2 for a,b in zip([0]+ends[:-2],ends[:-1]))
            and min(kv)>=2,"unsupported causal layout")
    if mode=="left":
        return ends[:-1]+[ends[-1]+1],list(kv),list(range(ends[-1]-1))+[ends[-1]]
    n=0 if mode=="native" else int(mode[6:])
    return (ends+list(range(ends[-1]+1,ends[-1]+1+n)),
            kv+[kv[-1]]*n,list(range(ends[-1])))


def prepare(t,body,mode):
    q,table=body["query"],body["block_table"]
    ends,kv,keep=layout(mode,body["actual_seq_lengths"],body["actual_seq_lengths_kv"])
    n=ends[-1]-len(q)
    if n:
        # A leading inactive query lets the final real singleton keep
        # its right-aligned endpoint. Suffixes have independent slots.
        dummy=q.new_zeros((n,*q.shape[1:]))
        if mode=="left":
            q=t.cat((q[:-1],dummy,q[-1:]),0)
        else:
            q=t.cat((q,dummy),0)
            table=t.cat((table,table[-1:].expand(n,-1)),0)
    require(q.shape[0]==ends[-1] and table.shape[0]==len(ends) and
            t.equal(q.cpu()[keep].view(t.int16),body["query"].cpu().view(t.int16))
            and t.equal(table[:len(body["block_table"])].cpu(),body["block_table"].cpu()),
            "real row changed")
    return dict(body,query=q,block_table=table,actual_seq_lengths=ends,actual_seq_lengths_kv=kv),keep


def invoke(t,op,body,mode,keep,live,scores):
    stream=t.npu.current_stream()
    clocks=[(t.npu.Event(enable_timing=True),t.npu.Event(enable_timing=True))
            for _ in range(PLAN["warm"]+PLAN["reps"])]
    held=[]
    for a,b in clocks:
        a.record()
        result=op(**body)
        b.record()
        held.append(result)
    stream.synchronize()
    outputs=[x[0] for x in held]
    require(len({x.data_ptr() for x in outputs})==len(clocks) and
            all(x.shape==body["query"].shape and x.dtype==t.bfloat16 and
                x.device==body["query"].device for x in outputs),"score ABI")
    cpu=t.stack(outputs).cpu().contiguous()
    require(bool(t.isfinite(cpu).all()),"nonfinite output including dummy")
    series=cpu[:,keep].contiguous()
    return dict(mode=mode,ids=catalog(t,series,scores,live),
                ns=[round(a.elapsed_time(b)*1e6) for a,b in clocks])


def rotate(i,live):
    j=i%len(MODES)
    return [m for m in MODES[j:]+MODES[:j] if m in live]


def summarize(blocks,scores,reference):
    check_catalog(scores,reference)
    require(0<len(blocks)<=PLAN["blocks"],"blocks")
    active=set(MODES)
    ids={m:[] for m in MODES}
    costs={m:[] for m in MODES}
    for i,block in enumerate(blocks):
        require(block and [x["mode"] for x in block]==rotate(i,active),"mode coverage")
        for record in block:
            m=record["mode"]
            series=record["ids"]
            require(len(series)==len(record["ns"])==PLAN["warm"]+PLAN["reps"]
                    and all(type(x) is int and 0<=x<len(scores) for x in series)
                    and all(type(x) is int and x>0 for x in record["ns"]),"trial")
            ids[m].extend(series)
            costs[m].extend(record["ns"][PLAN["warm"]:])
            if m!="native" and any(scores[x]["sha256"]!=reference for x in series):
                active.remove(m)
        require(len(active)>1 or i==len(blocks)-1,"late stop")
    require((len(blocks)==PLAN["blocks"] or len(active)==1) and
            set(sum(ids.values(),[]))==set(range(len(scores))),"premature stop or extra catalog entry")
    out={}
    for m in MODES:
        stats=compare_ids(ids[m],scores,True)
        stats.update(median_device_us=median(costs[m])/1000,
                     all_exact=not stats["different_from_capture"] and not stats["nonfinite_calls"])
        out[m]=stats
    return dict(arms=out,exact=all(x["all_exact"] for x in out.values()),
                formal=False,numerical_gate_passed=False,throughput_claim=False)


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
        scores,blocks=[],[]
        variants={m:prepare(t,kw,m) for m in MODES}
        active=set(MODES)
        op=npu.npu_fused_infer_attention_score
        for i in range(PLAN["blocks"]):
            batch=[]
            for mode in rotate(i,active):
                body,keep=variants[mode]
                item=invoke(t,op,body,mode,keep,live,scores)
                batch.append(item)
                if mode!="native" and any(scores[idx]["sha256"]!=reference for idx in item["ids"]):
                    active.remove(mode)
            blocks.append(batch)
            if len(active)==1:
                break
        require(signature()==original and prior.crosscheck(t,kw,load)==count
                and physical(0)==rank+2,"input mutation")
        record=dict(rank=rank,physical=rank+2,logical=0,manifest=pin,owner=m["owner"],
                    role=m["role"],layer=m["layer"],step=m["step"],kv_rows=count,
                    source=source(),sources=PINS,plan=PLAN,args=m["args"],args_sha256=args_digest(),
                    torch=str(t.__version__),torch_npu=str(npu.__version__),
                    reference=reference,blocks=blocks,scores=scores,
                    summary=summarize(blocks,scores,reference))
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
