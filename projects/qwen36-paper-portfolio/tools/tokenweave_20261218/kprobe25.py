"""Synthetic-only BF16 K-grouping diagnostic for a fixed 24-column ND F.linear.

Every logical row is ones. Each output column contains three exactly
representable BF16 terms whose exact dot is 1. For example, in FP32,
(2**26 - 2**26) + 1 gives 1 while (2**26 + 1) - 2**26 gives 0.
The signature is the complete bit vector, not a choice among fitted probes.
Only audit may see any scalar report. We test equality of pairs, never use
the observations as a lookup table or treat a path signature as a kernel ID.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import time

HERE=Path(__file__).resolve().parent
K=5120
N=24
RANKS=4
HEIGHTS=(7168,7184,7186,7187,7188,7190,7192,7200,7232,7296,8064)
WIDTHS=(16,32,64,128,160,256,320,512,640,1024,1280,2560)
ANCHORS={"A":(7188,2689),"R_at_A_width":(7188,2687),"R":(7186,2687)}
COMMON=6
SOURCES=("kprobe25.py","kprobe25_owner.sh","tw_capture.py","manifest24.py",
         "strict24.py","q64_audit.py")


def check(ok,why):
    if not ok:
        raise ValueError("kprobe25 "+why)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def identity(cfg):
    return sha256(json.dumps(cfg,sort_keys=True,allow_nan=False).encode()).hexdigest()


def columns(rank,bank):
    """First six lanes are a cross-device control. Remaining K triples differ.

    For each width, sample distinct interior tile boundaries spaced over K.
    The small control survives any binary FP32 addition order. The larger
    probes test all three placements of the unit term. 2**24 also probes
    sign-sensitive rounding at the FP32 significand boundary.
    """
    check(0<=rank<RANKS and 0<=bank<len(WIDTHS),"rank/bank")
    w=WIDTHS[bank]
    out=[]
    def add(points,exponent):
        i,j,k=points
        check(0<=i<j<k<K,"K positions")
        a=1<<exponent
        for values in ((1,a,-a),(a,1,-a),(a,-a,1)):
            out.append([list(points),list(values)])
    add((0,w-1,K-1),20)
    add((w-1,w,K-1),26)
    # No output-dependent search. Each quadrant gets its own rank.
    b=rank*(K//RANKS)+((bank*5+1)%79+1)*16
    c=rank*(K//RANKS)+((bank*7+17)%79+1)*16
    add((0,b-1,b),26)
    add((b-1,b,b+1),26)
    add((b-1,b,K-1),26)
    add((0,c,K-1),26)
    add((c-1,c,c+1),24)
    add((0,c-1,c),24)
    check(len(out)==N,"lane count")
    return out


def plan():
    cfg=dict(sources={k:digest(HERE/k) for k in SOURCES},
             heights=list(HEIGHTS),k=K,n=N,dtype="BF16",format=2,
             function="torch.nn.functional.linear",rows="ones",order="physical",
             anchors={k:list(v) for k,v in ANCHORS.items()},
             widths=list(WIDTHS),common_lanes=COMMON,repeats=2,
             banks=[[columns(r,i) for i in range(len(WIDTHS))] for r in range(RANKS)],
             comparison="all joint signatures equal iff retained real BF16 bits equal",
             holdout=[m for m in HEIGHTS if m not in (7188,7186)],
             formal=False,synthetic_only=True)
    return dict(cfg,pin=identity(cfg))


def load_plan(path,pin):
    cfg=json.loads(path.read_bytes())
    check(cfg.pop("pin")==pin==identity(cfg)==plan()["pin"],"pin, plan or sources")
    return cfg


def weight(t,cols):
    w=t.zeros((N,K),dtype=t.bfloat16,device="cpu")
    for j,(indices,values) in enumerate(cols):
        for i,v in zip(indices,values):
            w[j,i]=v
    return w


def nd(t,npu,x,rows,device):
    check(x.dtype==t.bfloat16 and x.device==device and x.shape==(rows,K) and
          x.is_contiguous() and x.storage_offset()==0 and
          int(npu.get_npu_format(x))==2,"BF16 ND input")
    return x


def compress(values):
    """Losslessly preserve each complete physical-row signature including -0."""
    palette={}
    runs=[]
    h=sha256()
    for i,raw in enumerate(values):
        h.update(raw)
        idx=palette.setdefault(raw,len(palette))
        if not runs or runs[-1][2]!=idx:
            runs.append([i,i+1,idx])
        else:
            runs[-1][1]+=1
    return dict(palette=[x.hex() for x in palette],runs=runs,raw_sha256=h.hexdigest())


def segment(t,npu,device,m,banks):
    import numpy as np
    x=nd(t,npu,t.ones((m,K),device=device,dtype=t.bfloat16),m,device)
    def once(w):
        y=t.nn.functional.linear(x,w,None)
        check(y.dtype==t.bfloat16 and y.device==device and y.shape==(m,N),"output ABI")
        return y.cpu().contiguous().view(t.int16).numpy().astype("<u2",copy=False)
    first=[once(w) for w in banks]
    for i in reversed(range(len(banks))):
        check(np.array_equal(first[i],once(banks[i])),"repeat drift")
    rows=np.ascontiguousarray(np.concatenate(first,axis=1),dtype="<u2")
    check(not np.any((rows&0x7f80)==0x7f80),"nonfinite")
    return dict(height=m,replayed=True,**compress(map(bytes,rows)))


def run(opt):
    cfg=load_plan(opt.plan,opt.pin)
    r=int(os.environ["LOCAL_RANK"])
    check(0<=r<RANKS and os.environ["WORLD_SIZE"]=="4" and
          os.environ["ASCEND_RT_VISIBLE_DEVICES"]=="0,1,2,3","rank")
    check(opt.out==Path(os.environ["QWEN_RUN_EVIDENCE"]).resolve()/"results","owner")
    import torch as t
    import torch_npu as npu
    import tw_capture
    t.set_num_threads(1)
    t.npu.set_device(r)
    physical=tw_capture.physical(r)
    check(physical==r+2,"device mapping")
    device=t.device("npu:"+str(r))
    with t.inference_mode(),(opt.out/f"rank-{r}.jsonl").open("x",buffering=1) as log:
        banks=[nd(t,npu,weight(t,b).to(device),N,device) for b in cfg["banks"][r]]
        header=dict(rank=r,physical=physical,worker=os.getpid(),pin=opt.pin,
                    columns=identity(cfg["banks"][r]),torch=t.__version__,torch_npu=npu.__version__,
                    op=cfg["function"],nd=2,synthetic_only=True)
        print(json.dumps(header,sort_keys=True),file=log)
        # Exclude first-use kernel startup only. This is a bounded diagnostic,
        # not a latency measurement. All measured passes include the host copy.
        warm=t.ones((HEIGHTS[0],K),dtype=t.bfloat16,device=device)
        t.nn.functional.linear(warm,banks[0],None).cpu()
        del warm
        begin=time.monotonic()
        for m in HEIGHTS:
            check(time.monotonic()-begin<60,"one-minute diagnostic budget")
            record=segment(t,npu,device,m,banks)
            record["elapsed_s"]=time.monotonic()-begin
            print(json.dumps(record,sort_keys=True),file=log)


def expand(item):
    m=item["height"]
    data=[bytes.fromhex(x) for x in item["palette"]]
    check(item["replayed"] is True and data and len(set(data))==len(data),"repeat/palette")
    for raw in data:
        check(len(raw)==2*N*len(WIDTHS),"signature size")
        vals=struct.unpack("<"+"H"*(N*len(WIDTHS)),raw)
        check(all((x&0x7f80)!=0x7f80 for x in vals),"nonfinite signature")
    rows=[]
    for a,b,i in item["runs"]:
        check(a==len(rows)<b<=m and 0<=i<len(data),"physical rows")
        rows.extend([data[i]]*(b-a))
    check(len(rows)==m and compress(rows)=={k:item[k] for k in ("runs","palette","raw_sha256")},
          "raw signature or intervals")
    return rows


def summary(partitions):
    palette={}
    labels={}
    counts={}
    for m,rows in partitions.items():
        labels[m]=[palette.setdefault(s,len(palette)) for s in rows]
        counts[m]=len(set(labels[m]))
    anchors={k:labels[m][i] for k,(m,i) in ANCHORS.items()}
    return labels,dict(classes=len(palette),per_height=counts,anchors=anchors)


def synthetic(workers):
    """Partition by all banks and ranks jointly, with global cross-M class IDs."""
    common={}
    diag=[]
    total=Counter()
    for rank,frames in enumerate(workers):
        lanes={}
        for m,rows in frames.items():
            shared=[]
            for raw in rows:
                if raw not in lanes:
                    lanes[raw]=b"".join(raw[i:i+2*COMMON] for i in range(0,len(raw),2*N))
                shared.append(lanes[raw])
            if rank==0:
                common[m]=shared
            check(common[m]==shared,"cross-device control drift")
            for raw,num in Counter(rows).items():
                vals=struct.unpack("<"+"H"*(N*len(WIDTHS)),raw)
                total["small_control_not_one"]+=num*sum(v!=0x3f80 for j,v in enumerate(vals) if j%N<3)
                total["other_than_zero_or_one"]+=num*sum(v not in (0,0x3f80) for v in vals)
        diag.append(summary(frames)[1])
    joint={m:list(zip(*(w[m] for w in workers))) for m in HEIGHTS}
    labels,result=summary(joint)
    runs={}
    for m,ids in labels.items():
        runs[m]=[]
        for i,v in enumerate(ids):
            if not runs[m] or v!=runs[m][-1][2]:
                runs[m].append([i,i+1,v])
            else:
                runs[m][-1][1]+=1
    result.update(runs=runs,common=summary(common)[1],cross_rank_control=True,
                  by_rank=diag,controls=dict(total),rows=sum(HEIGHTS))
    return labels,result

def retained(m,sweep):
    """Use only the retained intervals and independently retained 9-row window."""
    data={}
    def put(i,v):
        check(type(v) is int and -32768<=v<32768 and (v&0x7f80)!=0x7f80,"real BF16")
        check(0<=i<m and data.setdefault(i,v&65535)==(v&65535),"real overlap")
    runs=sweep["intervals"]
    check(len(runs)==min(128,sweep["count"]) and
          sweep["complete"] is (len(runs)==sweep["count"]),"retained region")
    for a,b,v in runs:
        check(a==len(data)<b<=m,"interval")
        for i in range(a,b):
            put(i,v)
    check((len(data)==m)==sweep["complete"] and len(sweep["neighborhood"])==9,"complete")
    for i,v in enumerate(sweep["neighborhood"],2684):
        put(i,v)
    return data


def metric(pairs):
    """Exact unordered-pair counts from contingency tables, without O(M**2) work."""
    def n2(n):
        return n*(n-1)//2
    table=Counter(pairs)
    x,y=Counter(),Counter()
    for (a,b),n in table.items():
        x[a]+=n
        y[b]+=n
    n=sum(table.values())
    same=sum(map(n2,table.values()))
    split=sum(map(n2,y.values()))-same
    merge=sum(map(n2,x.values()))-same
    different=n2(n)-same-split-merge
    return dict(rows=n,pairs=n2(n),predicted_classes=len(x),observed_values=len(y),
                same_correct=same,different_correct=different,
                false_merge=merge,false_split=split,
                equal_recall=same/(same+split) if same+split else None,
                different_recall=different/(different+merge) if different+merge else None,
                exact_relation=n>=2 and not (merge or split))


def evaluate(labels,scalar):
    observed={m:retained(m,scalar["sweep"][str(m)]) for m in HEIGHTS}
    actual={k:observed[m][i] for k,(m,i) in ANCHORS.items()}
    for k,bits in actual.items():
        check(scalar["order"]["observed"][k]["bits"]==f"0x{bits:04x}","real anchor drift")
    pred={k:labels[m][i] for k,(m,i) in ANCHORS.items()}
    anchors=[]
    for i,k in enumerate(ANCHORS):
        for other in list(ANCHORS)[i+1:]:
            p=pred[k]==pred[other]
            v=actual[k]==actual[other]
            anchors.append(dict(pair=[k,other],predicted_equal=p,observed_equal=v,correct=p==v))
    def score(heights):
        return metric((labels[m][i],v) for m in heights for i,v in observed[m].items())
    return dict(anchors=anchors,all_anchor_relations=all(a["correct"] for a in anchors),
                bits={k:f"0x{x:04x}" for k,x in actual.items()},pooled=score(HEIGHTS),
                holdout=score(m for m in HEIGHTS if m not in (7188,7186)),
                per_height={m:score([m]) for m in HEIGHTS},
                retained_rows={m:len(d) for m,d in observed.items()},
                all_physical_rows_retained=all(len(d)==m for m,d in observed.items()))


def audit(opt):
    import manifest24
    import strict24
    cfg=load_plan(opt.plan,opt.pin)
    strict24.q64_audit.closed(opt.out.parent)
    inventory=manifest24.inventory(opt.out.parent,opt.receipt)
    paths=[opt.out/f"rank-{i}.jsonl" for i in range(RANKS)]
    check(opt.out.name=="results" and set(opt.out.iterdir())==set(paths)<=inventory,"rank files")
    workers=[]
    heads=[]
    elapsed=[]
    for rank,path in enumerate(paths):
        head,*records=map(json.loads,path.read_bytes().splitlines())
        check(head["rank"]==rank and head["physical"]==rank+2 and head["pin"]==opt.pin and
              head["columns"]==identity(cfg["banks"][rank]) and head["op"]==cfg["function"]
              and head["nd"]==2 and head["synthetic_only"] is True,"worker")
        heads.append(head)
        check([r["height"] for r in records]==list(HEIGHTS),"height coverage")
        times=[r["elapsed_s"] for r in records]
        check(times==sorted(times) and 0<times[0]<=times[-1]<=60,"diagnostic budget")
        elapsed.append(times[-1])
        workers.append({r["height"]:expand(r) for r in records})
    check(len({h["worker"] for h in heads})==RANKS and
          len({(h["torch"],h["torch_npu"]) for h in heads})==1,"worker identity")
    labels,result=synthetic(workers)
    # Freeze all class IDs before opening any externally pinned scalar evidence.
    seal=identity(result)
    report=None
    check((opt.report is None)==(opt.report_sha is None),"need both report and SHA")
    if opt.report is not None:
        raw=opt.report.read_bytes()
        check(sha256(raw).hexdigest()==opt.report_sha,"real receipt SHA")
        doc=json.loads(raw)
        check(tuple(doc["service"])==strict24.REFERENCE and doc["formal"] is False
              and doc["summary"]["native"]["matches_both"]==176
              and strict24.valid(doc["pin"]) and strict24.valid(doc["receipt"])
              and doc["owner"]!=opt.out.parent.name,"real row bindings")
        report=dict(owner=doc["owner"],pin=doc["pin"],receipt=doc["receipt"],
                    sha256=opt.report_sha,service=doc["service"],**evaluate(labels,doc["scalar"]))
    return dict(owner=opt.out.parent.name,pin=opt.pin,receipt=opt.receipt,
                files={p.name:digest(p) for p in paths},workers=heads,elapsed_s=elapsed,
                synthetic=result,partition_sha256=seal,real_comparison=report,
                formal=False,numerical_gate_passed=False,hardware_order_identified=False,
                limitations=["Equality of finite signatures, no proof of reduction order",
                             "Observed row pairs only, no absolute scalar prediction",
                             "No service patch, token or throughput claim"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","check","run","audit"))
    for name in ("plan","out","report"):
        cli.add_argument("--"+name,type=lambda s:Path(s).resolve(strict=True))
    for name in ("pin","receipt","report-sha"):
        cli.add_argument("--"+name)
    args=cli.parse_args()
    if args.action!="audit":
        check(args.report is None and args.report_sha is None,"report is audit-only")
    if args.action=="run":
        run(args)
    elif args.action=="check":
        load_plan(args.plan,args.pin)
    else:
        print(json.dumps(plan() if args.action=="plan" else audit(args),sort_keys=True,allow_nan=False))
