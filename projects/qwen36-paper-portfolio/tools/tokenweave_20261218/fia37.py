"""Whole-batch, same-stream FIA agreement experiment for the sealed step 824.

No model hook. This sample can falsify a proposed guard, never admit it.
The captured output is used only after synchronization, never for selection.
All differences from that output remain in the strict exit status.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median

import stability31 as prior
from stability31 import base, require

HERE = Path(__file__).resolve().parent
PINS = {"replay31.py":"b89d37cafc31137543f6f3d7bee7242f1e996cdf3d482c5a7aa5ba184ca8f937",
        "stability31.py":"c71554a9668487f8a247570a15b525d0097c45d5b92c065d22213541f42c587d"}
CAPTURE = ("7a9636919af22d358ff6273e9785d00a7634146e7dddaefa3674ebe9f818ca39",
           "0108f52c64f7c77011aebda7adbc7eaaf42114f46bf755281d3e921ca75ba399",
           "aa847f0c00b4b113b0773012d6846eb692eb35b6e44786f2839b41b46f3cf7f6",
           "49022f62baa3e1113bcd7a307dcdb3723cf1f004b534699a450ac23c449fa3ef")
OWNER = "tw29-capturea31.v30Wh9aW"
N_BLOCKS, WARM, REPS = 16, 4, 128
ARMS = ("native","first","second","third","guard")
COLUMNS = [*ARMS,"agreement_mask","native_ns","first_ns","guard_ns"]


def verify():
    for m in (base,prior):
        name=m.__name__+".py"
        f=Path(m.__file__).resolve()
        require(f==HERE/name and sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest()==PINS[name],
                "source mismatch "+name)


def native_first(block, i):
    # AB BA BA AB, with the opposite order for the next block.
    return (i % 4 in (0,3)) != bool(block%2)


def select(t,a,b,c):
    """No host read or per-element vote. Only use the output if valid is true."""
    x,y,z = [v.contiguous().view(t.int16) for v in (a,b,c)]
    ab,ac,bc = (x==y).all(), (x==z).all(), (y==z).all()
    supported = ab | ac
    valid = supported | bc
    # In the all-different case this is just a placeholder with valid=False.
    out = t.where(supported, a, b)
    return out, t.stack((ab,ac,bc,valid))


def submit(t,op,body,block):
    """Enqueue independent native and guarded arms on the same stream."""
    stream=t.npu.current_stream()
    count=WARM+REPS
    clocks=[[t.npu.Event(enable_timing=True) for _ in range(5)] for _ in range(count)]
    records=[]
    flags=[]
    for i,(start,end,begin,first,stop) in enumerate(clocks):
        if native_first(block,i):
            start.record()
            n=op(**body)[0]
            end.record()
        begin.record()
        a=op(**body)[0]
        first.record()
        b=op(**body)[0]
        c=op(**body)[0]
        out,mask=select(t,a,b,c)
        stop.record()
        if not native_first(block,i):
            start.record()
            n=op(**body)[0]
            end.record()
        records.extend((n,a,b,c,out))
        flags.append(mask)
    stream.synchronize()
    require(stream==t.npu.current_stream(), "stream changed")
    source={x.untyped_storage().data_ptr() for x in body.values() if t.is_tensor(x)}
    ptrs={x.untyped_storage().data_ptr() for x in records}
    require(len(ptrs)==len(records) and not ptrs.intersection(source), "output alias")
    require(all(x.device==body["query"].device and x.dtype==t.bfloat16 and
                tuple(x.shape)==(25,6,256) for x in records), "output ABI")
    require(all(x.device==body["query"].device and x.dtype==t.bool and tuple(x.shape)==(4,)
                for x in flags), "flag ABI")
    def ns(a,b):
        return round(float(a.elapsed_time(b))*1_000_000)
    times=[[ns(s,e),ns(b,f),ns(b,g)] for s,e,b,f,g in clocks]
    # New outputs and the temporary stack are bounded to one block at a time.
    bits=t.stack(records).cpu().contiguous().view(t.int16)
    masks=[sum(int(x)<<j for j,x in enumerate(row)) for row in t.stack(flags).cpu().tolist()]
    return bits, masks, times


def register(t,series,live,values):
    ref=live.contiguous().view(t.int16)
    require(tuple(live.shape)==(25,6,256) and live.dtype==t.bfloat16 and
            live.device.type=="cpu" and bool(t.isfinite(live).all()),"reference")
    require(series.dtype==t.int16 and tuple(series.shape)==((WARM+REPS)*len(ARMS),25,6,256)
            and bool(t.isfinite(series.view(t.bfloat16)).all()),"score")
    ids={v["sha256"]:i for i,v in enumerate(values)}
    out=[]
    for tensor in series:
        key=sha256(tensor.numpy()).hexdigest()
        if key not in ids:
            ids[key]=len(values)
            values.append(dict(sha256=key,rows=(tensor!=ref).sum((-2,-1)).tolist()))
        out.append(ids[key])
    return out


def block_record(t,op,body,live,block,values):
    bits,masks,times=submit(t,op,body,block)
    ids=register(t,bits,live,values)
    trials=[ids[5*i:5*i+5]+[mask]+ms for i,(mask,ms) in enumerate(zip(masks,times))]
    return dict(block=block,trials=trials)


def summarize(blocks,values,reference):
    """Independently infer matches from full output digests and check device flags."""
    require([b["block"] for b in blocks]==list(range(N_BLOCKS)), "block coverage")
    digests={v["sha256"] for v in values}
    require(len(digests)==len(values) and
            all(re.fullmatch(r"[a-f0-9]{64}",s) for s in digests|{reference}), "digest")
    for v in values:
        rows=v["rows"]
        require(len(rows)==25 and all(type(n) is int and 0<=n<=6*256 for n in rows)
                and (sum(rows)==0)==(v["sha256"]==reference), "row counts")
    per={k:dict(different_calls=0,different_measured=0,changed_words=0,changed_slot11=0)
         for k in ARMS}
    rejects=[]
    altered=[]
    observed=set()
    pairs=[]
    correct=wrong=0
    for block in blocks:
        j=block["block"]
        require(len(block["trials"])==WARM+REPS, "trial coverage")
        for i,row in enumerate(block["trials"]):
            require(len(row)==len(COLUMNS) and all(type(x) is int for x in row) and
                    all(0<=idx<len(values) for idx in row[:5]), "trial")
            n,a,b,c,y,flags,tn,ta,tg=row
            require(tn>0 and tg>=ta>0, "event order")
            observed.update(row[:5])
            same=(a==b)+2*(a==c)+4*(b==c)
            require(flags==same+8*bool(same) and y==(a if same&3 else b), "device selection")
            if not same:
                rejects.append([j,i])
            measured=i>=WARM
            if measured:
                pairs.append((native_first(j,i),tn,ta,tg))
            for arm,idx in zip(ARMS,row[:5]):
                stat=per[arm]
                rows=values[idx]["rows"]
                if any(rows):
                    stat["different_calls"]+=1
                    stat["different_measured"]+=int(measured)
                    stat["changed_words"]+=sum(rows)
                    stat["changed_slot11"]+=sum(rows[22:24])
            if same and y!=a:
                altered.append([j,i])
                correct+=int(values[y]["sha256"]==reference)
                wrong+=int(values[a]["sha256"]==reference)
    require(observed==set(range(len(values))), "unreferenced score")
    ok=not rejects and not per["guard"]["different_calls"]
    exact=ok and not any(p["different_calls"] for p in per.values())
    def cost(ps):
        return dict(pairs=len(ps),native_us=median(p[1] for p in ps)/1000,
                    first_us=median(p[2] for p in ps)/1000,guard_us=median(p[3] for p in ps)/1000,
                    paired_extra_us=median(p[3]-p[1] for p in ps)/1000,
                    paired_extra_over_first_us=median(p[3]-p[2] for p in ps)/1000)
    return dict(exact=exact, guard_live_exact=ok, counts=per, rejects=rejects, changed_selection=altered,
                first_recovered=correct, first_corrupted=wrong, calls=4*N_BLOCKS*(WARM+REPS),
                diagnosis=("guard_rejected" if not ok else
                           "first_disagreement_recovered_in_sample" if correct else
                           "no_first_disagreement_seen"),
                timing=cost(pairs),order_costs={k:cost([p for p in pairs if p[0]==v])
                                               for k,v in (("native_first",True),("guard_first",False))},
                formal=False,numerical_approval=False,fix_proven=False)


def source():
    return sha256(Path(__file__).read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def audit(data):
    verify()
    rank=data["rank"]
    require(type(rank) is int and rank in range(4) and data["physical"]==rank+2
            and data["manifest"]==CAPTURE[rank] and data["owner"]==OWNER
            and data["layer"]==3 and data["step"]==824, "rank or capture")
    require(data["source"]==source() and data["sources"]==PINS and data["columns"]==COLUMNS and
            data["warmup"]==WARM and data["measured_per_block"]==REPS and
            data["kv_rows"]==2*sum(base.LENGTHS), "execution binding")
    stats=summarize(data["blocks"],data["values"],data["reference"])
    require(stats==data["summary"], "recomputed result")
    return stats


def run(rank,directory,pin):
    verify()
    require(rank in range(4) and pin==CAPTURE[rank], "unexpected capture")
    m,load=base.get_source(directory,pin,rank)
    require(m["owner"]==OWNER and m["role"]=="Aobs", "wrong owner")
    import torch as t
    import torch_npu as npu
    from tw_capture import physical
    t.set_num_threads(1)
    t.npu.set_device(0)
    require(physical(0)==rank+2 and t.npu.device_count()==1, "physical mapping")
    with t.no_grad():
        kw,_,live=base.inputs(t,m,load)
        k,v,table=(kw[key] for key in ("key","value","block_table"))
        require(k.untyped_storage().data_ptr()==v.untyped_storage().data_ptr() and
                k.storage_offset()==0 and v.storage_offset()==base.PART and
                tuple(k.stride())==tuple(v.stride())==(2*base.PART,256,1) and
                tuple(table.shape)==(13,266) and table.dtype==t.int32, "live KV layout")

        def signature():
            for key,part in (("query","q.bin"),("atten_mask","mask.bin"),("block_table","table.bin")):
                x=kw[key] if key!="block_table" else table[:13,:260]
                digest=sha256(x.cpu().contiguous().view(t.uint8).numpy()).hexdigest()
                require(digest==m["files"][part]["sha256"], "input bytes "+key)
            return {key:(x._version,x.data_ptr()) for key,x in kw.items() if t.is_tensor(x)}

        signature_before=signature()
        count=prior.crosscheck(t,kw,load)
        reference=sha256(live.contiguous().view(t.int16).numpy()).hexdigest()
        require(reference==m["files"]["score.bin"]["sha256"], "score pin")
        values=[]
        blocks=[block_record(t,npu.npu_fused_infer_attention_score,kw,live,i,values)
                for i in range(N_BLOCKS)]
        require(signature()==signature_before and prior.crosscheck(t,kw,load)==count and
                physical(0)==rank+2 and all(kw[key]==x for key,x in base.KW.items()), "input mutation")
        record=dict(rank=rank,physical=rank+2,manifest=pin,owner=m["owner"],source=source(),sources=PINS,
                    torch=str(t.__version__),torch_npu=str(npu.__version__),columns=COLUMNS,
                    step=m["step"],layer=m["layer"],kv_rows=count,reference=reference,
                    warmup=WARM,measured_per_block=REPS,blocks=blocks,values=values,
                    summary=summarize(blocks,values,reference),
                    scope="Private same-stream replay. No graph, no model feedback. "
                          "Costs include device comparisons and selection, exclude downstream rejection. "
                          "All invalid placeholders are rejected. Raw mismatches remain failures.")
        audit(record)
        return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank",type=int,choices=range(4))
    parser.add_argument("directory",type=Path,nargs="?")
    parser.add_argument("pin",nargs="?")
    parser.add_argument("--audit",type=Path)
    try:
        args=parser.parse_args()
        fields=(args.rank,args.directory,args.pin)
        if args.audit:
            if any(x is not None for x in fields):
                parser.error("--audit takes only the sealed replay result")
            require(args.audit.is_file() and not args.audit.is_symlink(), "invalid receipt")
            result=audit(json.loads(args.audit.read_bytes()))
            status=0  # Successful recheck can reproduce a strict failure.
        else:
            if any(x is None for x in fields):
                parser.error("--rank, directory and pin required")
            result=run(*fields)
            status=0 if result["summary"]["exact"] else 2
    except SystemExit as exc:
        raise SystemExit(1 if exc.code else 0)
    print(json.dumps(result,sort_keys=True,allow_nan=False,separators=(",",":")))
    raise SystemExit(status)


if __name__=="__main__":
    main()
