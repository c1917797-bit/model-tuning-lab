"""Reformer Eq. (10) FFN chunking inside the local TokenWeave projection chain.

Only the FFN is replaced. test_ffn verifies the remainder against the pinned
tw_stream.compute source. The production plugin is never changed or imported.
"""
from contextlib import nullcontext

FIELDS=("o","ar1","norm1","res1","up","act","down","ar2","norm2","res2","q")


def blocked(t, x, d, cap, trace):
    """Emit complete contiguous Down before the one original reduction per piece."""
    if type(cap) is not int or cap <= 0 or len(x) <= 0:
        raise ValueError("invalid row block")
    linear = t.nn.functional.linear
    y = x.new_empty((len(x), d["wd"].shape[0]))
    ups, acts = [], []
    for start in range(0, len(x), cap):
        stop = min(start + cap, len(x))
        u = linear(x[start:stop], d["wup"])
        v = t.ops.npu.npu_swiglu(u)
        if trace:
            ups.append(u)
            acts.append(v)
        del u
        # The additional copy is part of the measured path. Never reduce a
        # subchunk separately or change the reduction ownership of a row.
        y[start:stop].copy_(linear(v, d["wd"]))
        del v
    if trace:
        return t.cat(ups), t.cat(acts), y
    return None, None, y


def compute(t,d,ar,norm,order=None,k=None,stream=None,trace=False,profile=None,
            cap=1536,checkpoint=None):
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
        if cap is None:
            u=linear(h["norm1"],d["wup"])
            v=t.ops.npu.npu_swiglu(u)
            y=linear(v,d["wd"])
        else:
            u,v,y=blocked(t,h["norm1"],d,cap,trace)
        mark(f"mlp.{i}.end")
        if trace:
            h.update(up=u,act=v,down=y)
        enqueue(i,y,h["res1"],"2")
        if not trace:
            del u,v
            for key in ("norm1","res1","ar2"):
                h.pop(key)
    del y
    if checkpoint is not None:
        checkpoint()
    for i,h in enumerate(stages):
        wait(i,"2")
        mark(f"q.{i}.start")
        h["q"]=linear(h["norm2"],d["wq"])
        mark(f"q.{i}.end")
    keys=FIELDS if trace else ("res2","norm2","q")
    if order is None:
        return {key:stages[0][key] for key in keys}
    return {key:t.index_select(t.cat([h[key] for h in stages]),0,inv) for key in keys}
