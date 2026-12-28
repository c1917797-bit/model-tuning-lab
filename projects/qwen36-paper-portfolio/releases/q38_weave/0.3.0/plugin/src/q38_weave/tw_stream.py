"""TokenWeave figure 7b. Interleave both reductions and their residual norms.

Inputs are stateless real mixed-frame activations. No attention/KV/state operation
runs on permuted data. Keep BA in original order on the GDN path.
"""
from contextlib import nullcontext

FIELDS=("o","ar1","norm1","res1","up","act","down","ar2","norm2","res2","q")


def permutations(n,k):
    # All rows within a native 1/12 zone have identical reduction ownership.
    # Leave any row crossing a fractional boundary in the uneven piece.
    if not 0<k<n or (k%12 and (n-k)%12):
        raise ValueError("not a whole-row partition")
    first=k%12==0
    m=(k if first else n-k)//12
    a=[]
    for j in range(12):
        left=(n*j+11)//12
        if left+m>n*(j+1)//12:
            raise ValueError("cross-zone run")
        a.extend(range(left,left+m))
    selected=set(a)
    b=[i for i in range(n) if i not in selected]
    perm=a+b if first else b+a
    if sorted(perm)!=list(range(n)):
        raise ValueError("permutation")
    inv=[0]*n
    for i,x in enumerate(perm):
        inv[x]=i
    return perm,inv


def cuts(n):
    # Retain exact paper offsets where applicable, plus a whole-zone round-up.
    orig=[n//2+j for j in (0,64,128,192,256,512) if not n%2]
    base=[k for k in orig if k%12==0 or (n-k)%12==0]
    aligned=[((n+23)//24)*12,((n+383)//384)*192]
    return list(dict.fromkeys(k for k in base+aligned if 0<k<n))


def indices(t,device,n,k):
    return tuple(t.tensor(v,dtype=t.long,device=device) for v in permutations(n,k))


def compute(t,d,ar,norm,order=None,k=None,stream=None,trace=False,profile=None):
    """Same primitive sequence for intact, serialized and interleaved calls."""
    main=t.npu.current_stream() if stream is not None else None
    linear=t.nn.functional.linear
    def mark(name):
        if profile is not None:
            e=t.npu.Event(enable_timing=True)
            e.record()
            profile[name]=e
    if order is None:
        x,r=[d["x"]],[d["res"]]
    else:
        idx,inv=order
        x=t.index_select(d["x"],0,idx).split([k,len(idx)-k],0)
        r=t.index_select(d["res"],0,idx).split([k,len(idx)-k],0)
    # Use separate completion events for each half. The first MLP must not
    # wait for the other half's all-reduce. Keep producer storage live.
    retain=[]
    stages=[{} for _ in x]
    def enqueue(i,a,res,j):
        if stream is not None:
            ready=t.npu.Event()
            ready.record()
            retain.append(ready)
        with t.npu.stream(stream) if stream is not None else nullcontext():
            if stream is not None:
                stream.wait_event(ready)
                a.record_stream(stream)
                res.record_stream(stream)
            mark(f"ar{j}.{i}.start")
            y=ar(a)
            u,v=norm(y,res,d["w"+j])
            mark(f"ar{j}.{i}.end")
            stages[i].update({"ar"+j:y,"norm"+j:u,"res"+j:v})
            if stream is not None:
                done=t.npu.Event()
                done.record()
                stages[i]["done"+j]=done
    def wait(i,j):
        h=stages[i]
        if stream is not None:
            main.wait_event(h["done"+j])
            h["norm"+j].record_stream(main)
            h["res"+j].record_stream(main)
            if trace:
                h["ar"+j].record_stream(main)
    for i in range(len(x)):
        mark(f"o.{i}.start")
        y=linear(x[i],d["wo"])
        mark(f"o.{i}.end")
        stages[i]["o"]=y
        enqueue(i,y,r[i],"1")
        if not trace:
            stages[i].pop("o")
            stages[i].pop("ar1")
    del x,r
    for i,h in enumerate(stages):
        wait(i,"1")
        mark(f"mlp.{i}.start")
        u=linear(h["norm1"],d["wup"])
        v=t.ops.npu.npu_swiglu(u)
        y=linear(v,d["wd"])
        mark(f"mlp.{i}.end")
        if trace:
            h.update(up=u,act=v,down=y)
        enqueue(i,y,h["res1"],"2")
        if not trace:
            del u,v
            for key in ("norm1","res1","ar2"):
                h.pop(key)
    del y
    for i,h in enumerate(stages):
        wait(i,"2")
        mark(f"q.{i}.start")
        h["q"]=linear(h["norm2"],d["wq"])
        mark(f"q.{i}.end")
    keys=FIELDS if trace else ("res2","norm2","q")
    if order is None:
        return {key:stages[0][key] for key in keys}
    return {key:t.index_select(t.cat([h[key] for h in stages]),0,inv) for key in keys}
