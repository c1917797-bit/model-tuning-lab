"""Private TP1 replay of one TP4 rank from capture31. No service hooks.

The source is one layer-3 native FIA batch. Do not select or substitute
any output. Compare the full, unchanged batch at identical live KV contents.
"""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median

import stability31 as prior
from stability31 import base, require

HERE = Path(__file__).resolve().parent
PINS = {"replay31.py":"b89d37cafc31137543f6f3d7bee7242f1e996cdf3d482c5a7aa5ba184ca8f937",
        "stability31.py":"c71554a9668487f8a247570a15b525d0097c45d5b92c065d22213541f42c587d"}
ARMS = ("native","q","q_mask")
LAYOUTS = ("original","rotate127")
BLOCKS = 2
WARM = 6
REPS = 132


def verify():
    for m in (base,prior):
        name = m.__name__+".py"
        f = Path(m.__file__).resolve()
        require(f==HERE/name and sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest()==PINS[name],
                "replay source "+name)


def schedule(block):
    require(block in range(BLOCKS) and REPS>=128 and REPS%6==WARM%6==0,"coverage")
    # All six permutations. Every arm appears twice at each position and
    # precedes each other arm in exactly half of the measured triples.
    cycle = ((0,1,2),(2,1,0),(1,2,0),(0,2,1),(2,0,1),(1,0,2))
    seq = cycle*((WARM+REPS)//6)
    if block:
        seq = tuple(tuple(reversed(v)) for v in reversed(seq))
    return [[ARMS[k] for k in v] for v in seq]


def as_private(t,src):
    require(src.numel()>0 and src.storage_offset()>=0,"empty input")
    d = dict(shape=list(src.shape),stride=list(src.stride()),offset=src.storage_offset())
    n = base.nitems(d)
    require(n*src.element_size()<=32*1024**2,"private buffer size")
    return t.empty(n,dtype=src.dtype,device=src.device).as_strided(
        src.shape,src.stride(),src.storage_offset())


def build(t,kw):
    q = as_private(t,kw["query"])
    mask = as_private(t,kw["atten_mask"])
    sources = {x.untyped_storage().data_ptr() for x in kw.values() if t.is_tensor(x)}
    new = {x.untyped_storage().data_ptr() for x in (q,mask)}
    require(len(new)==2 and not new.intersection(sources),"input alias")
    # The two private variants use the SAME Q buffer, serialized by the
    # current stream. Only the last arm replaces and rewrites the mask.
    return dict(native=kw,q=dict(kw,query=q),q_mask=dict(kw,query=q,atten_mask=mask))


def byte_hash(t,x):
    return sha256(x.detach().cpu().contiguous().view(t.uint8).numpy()).hexdigest()


def measure(t,values,live,times,order,name):
    require(len(values)==len(times)==len(order)==WARM+REPS,"call count")
    require(tuple(live.shape)==(25,6,256) and live.dtype==t.bfloat16 and
            live.device.type=="cpu" and bool(t.isfinite(live).all()),"reference")
    cpu = t.stack(values).cpu().contiguous()
    require(cpu.dtype==t.bfloat16 and tuple(cpu.shape)==(len(order),25,6,256) and
            bool(t.isfinite(cpu).all()),"output ABI")
    bits = cpu.view(t.int16)
    count = (bits!=live.contiguous().view(t.int16)).sum((-2,-1))
    first = (bits!=bits[:1]).sum((-2,-1))
    hashes = [sha256(v.numpy()).hexdigest() for v in bits]
    ms = times[WARM:]
    require(all(isfinite(v) and v>=0 for v in ms) and median(ms)>0,"device time")
    mismatch = count.any(-1).nonzero().flatten().tolist()
    return dict(calls=len(order),measured=REPS,unique=len(set(hashes)),
                unique_measured=len(set(hashes[WARM:])),changed_vs_live=int(count.sum()),
                different_calls=len(mismatch),different_measured=sum(i>=WARM for i in mismatch),
                different_call_examples=mismatch[:12],changed_rows=count.sum(0).tolist(),
                changed_slot11=int(count[:,22:24].sum()),changed_vs_repeat=int(first.sum()),
                series=sha256(bits.numpy()).hexdigest(),live_equal=not mismatch,
                median_ms=median(ms),median_ms_by_launch_position=[
                    median(v for v,ids in zip(ms,order[WARM:]) if ids[j]==name) for j in range(3)])


def sweep(t,op,kw,live,block):
    seq = schedule(block)
    arms = build(t,kw)
    before = {k:x._version for k,x in kw.items() if t.is_tensor(x)}
    src = {k:byte_hash(t,kw[k]) for k in ("query","atten_mask","block_table")}
    q,mask = (arms["q_mask"][k] for k in ("query","atten_mask"))
    q0,m0 = q._version,mask._version
    stream = t.npu.current_stream()
    samples = {k:[] for k in ARMS}
    events = [(t.npu.Event(enable_timing=True),t.npu.Event(enable_timing=True))
              for _ in range(len(seq)*3)]
    it = iter(events)
    # No device reads, waits, CPU copies, validation or clock queries between
    # these submissions. Retain every output until the stream completes.
    for ids in seq:
        for name in ids:
            start,stop = next(it)
            body = arms[name]
            start.record()
            if name!="native":
                q.copy_(kw["query"])
            if name=="q_mask":
                mask.copy_(kw["atten_mask"])
            result = op(**body)[0]
            stop.record()
            samples[name].append((result,start,stop))
    stream.synchronize()
    require(t.npu.current_stream()==stream and q._version==q0+2*len(seq) and
            mask._version==m0+len(seq),"buffer write counts or stream")
    require(before=={k:x._version for k,x in kw.items() if t.is_tensor(x)} and
            all(byte_hash(t,kw[k])==h for k,h in src.items()) and
            byte_hash(t,q)==src["query"] and byte_hash(t,mask)==src["atten_mask"],
            "source mutation or stale private buffer")
    outputs = [z[0] for group in samples.values() for z in group]
    pointers = {x.untyped_storage().data_ptr() for x in outputs}
    forbidden = {x.untyped_storage().data_ptr() for x in arms["q_mask"].values()
                 if t.is_tensor(x)}|{kw[k].untyped_storage().data_ptr() for k in ("query","atten_mask")}
    require(len(pointers)==len(outputs) and not pointers.intersection(forbidden) and
            all(x.device==q.device and x.dtype==q.dtype and x.shape==q.shape for x in outputs),
            "output alias or shape")
    elapsed = {k:[float(a.elapsed_time(b)) for _,a,b in rec] for k,rec in samples.items()}
    measurements = {}
    for name in ARMS:
        rec = samples[name]
        report = measure(t,[x[0] for x in rec],live,elapsed[name],seq,name)
        if name!="native":
            paired = [x-y for x,y in zip(elapsed[name][WARM:],elapsed["native"][WARM:])]
            report.update(median_extra_ms=median(paired),
                          wins_vs_native=sum(v<0 for v in paired))
        measurements[name] = report
    return dict(arms=measurements,q_writes=q._version-q0,mask_writes=mask._version-m0)


def verdict(rows):
    expected = [(b,k) for b in range(BLOCKS) for k in (LAYOUTS if not b else LAYOUTS[::-1])]
    require([(r["block"],r["layout"]) for r in rows]==expected,"layout coverage")
    for row in rows:
        require(set(row["arms"])==set(ARMS) and row["kv_rows"]==2*sum(base.LENGTHS) and
                row["q_writes"]==2*(WARM+REPS) and row["mask_writes"]==WARM+REPS,"replay coverage")
        for a in row["arms"].values():
            require(a["calls"]==WARM+REPS and a["measured"]==REPS and
                    1<=a["unique_measured"]<=a["unique"]<=a["calls"] and
                    (a["unique"]==1)==(a["changed_vs_repeat"]==0) and
                    (a["live_equal"]==(a["different_calls"]==0)==(a["changed_vs_live"]==0)) and
                    len(a["changed_rows"])==25 and sum(a["changed_rows"])==a["changed_vs_live"] and
                    a["changed_slot11"]==sum(a["changed_rows"][22:24]),"coverage or word counts")
    exact = {k:all(row["arms"][k]["live_equal"] for row in rows) for k in ARMS}
    varied = [[r["block"],r["layout"]] for r in rows if r["arms"]["native"]["unique_measured"]>1]
    result = {}
    for k in ARMS[1:]:
        result[k] = ("candidate_mismatch" if not exact[k] else
                     "no_native_instability_observed" if not varied else
                     "live_exact_with_native_transient_in_this_sample")
    return dict(exact=all(exact.values()),all_live_equal_by_arm=exact,
                native_unstable_blocks=varied,diagnosis=result,fix_proven=False,
                formal=False,numerical_approval=False,model_acceptance=False)


def run(rank,directory,pin):
    verify()
    m,load = base.get_source(directory,pin,rank)
    import torch as t
    import torch_npu as npu
    from tw_capture import physical
    t.set_num_threads(1)
    t.npu.set_device(0)
    require(physical(0)==rank+2 and t.npu.device_count()==1,"physical mapping")
    with t.no_grad():
        kw,_,live = base.inputs(t,m,load)
        k,v,table = (kw[key] for key in ("key","value","block_table"))
        require(k.untyped_storage().data_ptr()==v.untyped_storage().data_ptr() and
                k.storage_offset()==0 and v.storage_offset()==base.PART and
                tuple(k.stride())==tuple(v.stride())==(2*base.PART,256,1) and
                tuple(table.shape)==(13,266) and table.dtype==t.int32,"live KV layout")
        pages = len(k)
        both = k.as_strided((pages,2*base.PART),(2*base.PART,1))
        clean = both.clone()
        ids = table[:13,:260].cpu().long()
        rows = []
        for block in range(BLOCKS):
            for layout in (LAYOUTS if not block else LAYOUTS[::-1]):
                to = prior.plan(pages,"original" if layout=="original" else "rotate")
                require(sorted(to)==list(range(pages)),"page map")
                inv = [0]*pages
                for i,j in enumerate(to):
                    inv[j] = i
                mapped = t.tensor(to,dtype=t.long,device="cpu")[ids]
                both.copy_(clean.index_select(0,t.tensor(inv,device=k.device,dtype=t.long)))
                table[:13,:260].copy_(mapped.to(t.int32))
                count = prior.crosscheck(t,kw,load)
                record = sweep(t,npu.npu_fused_infer_attention_score,kw,live,block)
                require(prior.crosscheck(t,kw,load)==count,"KV changed")
                rows.append(dict(block=block,layout=layout,kv_rows=count,**record))
        return dict(rank=rank,physical=physical(0),manifest=pin,owner=m["owner"],layouts=rows,
                    calls_per_arm_per_block_layout=WARM+REPS,warmup=WARM,measured=REPS,
                    source=sha256(Path(__file__).read_bytes()).hexdigest(),sources=PINS,
                    torch=str(t.__version__),torch_npu=str(npu.__version__),
                    scope="Single rank. Original batch. Events include copies. "
                          "Medians exclude warmup. Bit checks include warmup. "
                          "Separate submission blocks reuse the same source capture.",
                    **verdict(rows))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rank",type=int,required=True,choices=range(4))
    cli.add_argument("directory",type=Path)
    cli.add_argument("pin")
    try:
        args = cli.parse_args()
    except SystemExit as exc:
        raise SystemExit(1 if exc.code else 0)
    report = run(args.rank,args.directory,args.pin)
    print(json.dumps(report,sort_keys=True,allow_nan=False))
    raise SystemExit(0 if report["exact"] else 2)
