"""S99. S38 three-piece TP4 chain with S34 BF16 sharded residuals.

Only the two regular pieces use exchange, owner-side additions, local
AddRMSNorm and plain AllGather. The ragged tail keeps SUM. The last two
residual restores are inside B's clock. Same NZ weights, same ordering.
No changes to the service, original BA order or MTP state.
"""
import json
from math import isfinite
import os
from pathlib import Path
import time

import flux92 as parent
from flux92 import r, c, e, check, sha, identity

HERE = Path(__file__).resolve().parent
FIELDS = ("o", *parent.FIELDS)
TAIL = parent.TAIL
MODE = "zones"


def plan(root, rank=None):
    prev = c.plan(root, rank)
    check(prev["pin"] == parent.PARENT and sha(c.__file__) ==
          "0f283f2fe8cb955de87ea5415faac1d09131cedd310fb9383f7828d2e5189dd3"
          and c.HERE == e.HERE == r.HERE and sha(parent.__file__) ==
          "5005f2df217bd0a2d40e2e9e7ff058a7c94d1b3bf774589ef3e201b163c6f204", "parents")
    tree = e.frozen(Path(os.environ["Q38_EXCHANGE_TREE"]))
    extra = {f:sha(HERE/f) for f in ("split99.py", "split99_owner.sh")}
    out = dict(prev, stage="split99", parent=prev["pin"], files99=extra, order_by_zone=tree,
               fields=list(FIELDS), comm_mode=MODE, schedule="O012 MLP012 Q012, two streams",
               local="BF16 x3 by zone, quarter residual until full residual at end, native tail",
               format_AB="S38", outside="weight packing, index setup, no model service or BA",
               pairs=c.PAIRS, minimum=c.FLOOR, formal=False)
    out.pop("pin")
    return dict(out, pin=identity(out))


def compute(t, dist, rank, d, parts, weights, stream, arm, trace):
    main=t.npu.current_stream()
    norm=t.ops._C_ascend.npu_add_rms_norm_bias
    linear=t.nn.functional.linear
    # Retain cross-stream tensors through all corresponding waits. The caller
    # holds keep until end.synchronize(). No allocator-side implicit dependency.
    keep=[]
    results=[{} for _ in parts]

    def submit(i,stage,x,skip):
        local = arm=="B" and i<2
        sl=parts[i][1]
        if trace and not local:
            x=x.clone()
        keep.append((x,skip))
        stream.wait_stream(main)
        with t.npu.stream(stream):
            if local:
                reduced=e.exchange(t,dist,x,rank)
                if stage==1:
                    skip=skip[sl]
            else:
                dist.all_reduce(x)
                reduced=x
            value,_,res=norm(reduced,skip,d["w"+str(stage)],None,1e-6)
            if local:
                full=x.new_empty(x.shape)
                dist.all_gather_into_tensor(full,value)
            else:
                full=value
            done=t.npu.Event()
            done.record()
        keep.append((full,res,done))
        if trace:
            results[i]["ar"+str(stage)]=reduced
        return full,res,done

    def wait(slot):
        main.wait_event(slot[2])
        return slot[:2]

    first=[]
    for i,(_,_,ix) in enumerate(parts):
        x=t.index_select(d["x"],0,ix)
        res=t.index_select(d["res"],0,ix)
        o=linear(x,weights["wo"])
        if trace:
            results[i]["o"]=o
        first.append(submit(i,1,o,res))
    second=[]
    for i in range(3):
        value,res=wait(first[i])
        up=linear(value,weights["wup"])
        act=t.ops.npu.npu_swiglu(up)
        down=linear(act,d["wd"])
        if trace:
            results[i].update(norm1=value,res1=res,up=up,act=act,down=down)
        second.append(submit(i,2,down,res))
        del up,act,down
    # These are final-edge restores. Queue behind all six original waits on
    # the communication lane. No extra copies or collectives in the SUM arm.
    restored=[]
    if arm=="B":
        with t.npu.stream(stream):
            for value,res,_ in second[:2]:
                whole=value.new_empty(value.shape)
                dist.all_gather_into_tensor(whole,res)
                restored.append(whole)
    for i in range(3):
        value,res=wait(second[i])
        results[i].update(norm2=value,res2=restored[i] if i<len(restored) else res,
                          q=linear(value,weights["wq"]))
    main.wait_stream(stream)
    return results, keep


def compare(t,parts,outputs,arm,trace):
    keys=FIELDS if trace else TAIL
    check(len(parts)==len(outputs)==3,"piece coverage")
    counts=[]
    for i,((data,sl,_),got) in enumerate(zip(parts,outputs)):
        check(set(got)==set(keys),"field coverage")
        for key in keys:
            ref,actual=data[key],got[key]
            if arm=="B" and i<2 and key in ("ar1","res1","ar2"):
                ref=ref[sl]
            check(ref.shape==actual.shape and actual.device==ref.device
                  and ref.dtype==actual.dtype==t.bfloat16,"ABI "+key)
            counts.append(int(t.count_nonzero(actual.view(t.int16)!=ref.view(t.int16)).item()))
    return counts


def frame(t, dist, rank, d, n):
    import torch_npu as npu
    params=parent.weights(t,npu,d)
    wo=d["wo"]
    check(int(npu.get_npu_format(wo))==2 and wo.is_contiguous(),"source O")
    params["wo"]=npu.npu_format_cast(wo,29)
    check(int(npu.get_npu_format(params["wo"]))==29 and
          t.equal(npu.npu_format_cast(params["wo"],2).view(t.int16),wo.view(t.int16)),"NZ O")
    parts=[]
    for idx in r.parts(n):
        ix=t.tensor(idx,dtype=t.long,device=d["o"].device)
        data={k:d[k].index_select(0,ix) for k in FIELDS}
        q=len(idx)//4
        parts.append((data,slice(rank*q,(rank+1)*q),ix))
    stream=t.npu.Stream()
    begin, end = [t.npu.Event(enable_timing=True) for _ in range(2)]

    def sample(arm, trace):
        dist.barrier()
        t.npu.synchronize()
        base = t.npu.memory_allocated()
        t.npu.reset_peak_memory_stats()
        start = time.perf_counter_ns()
        begin.record()
        outputs, keep = compute(t, dist, rank, d, parts, params, stream, arm, trace)
        end.record()
        end.synchronize()
        wall = (time.perf_counter_ns()-start)*1e-6
        ms = float(begin.elapsed_time(end))
        peak = t.npu.max_memory_allocated() - base
        return dict(wall=wall, device=ms, extra=peak, diff=compare(t,parts,outputs,arm,trace))

    records = []
    for i in range(-3, c.PAIRS):
        order = "AB" if i==-3 else c.order(i)
        values = {a:sample(a, i==-3) for a in order}
        fail = t.tensor([int(any(any(x["diff"]) for x in values.values()))],
                        dtype=t.int32, device=d["o"].device)
        dist.all_reduce(fail)
        bad = int(fail.item())
        records.append(dict(index=i, order=order, samples=values, failed_ranks=bad))
        if bad:
            break
    return records


def inspect(cfg, docs):
    check(len(docs)==4 and len({d["pid"] for d in docs})==4, "rank count")
    for rank, d in enumerate(docs):
        check(all(type(d[k]) is int for k in ("rank","physical","pid")) and d["pid"]>0,
              "worker fields")
        check((d["rank"], d["physical"], d["pin"], d["env"])==(rank, rank+2, cfg["pin"], cfg["env"])
              and d["backend"]=="hccl" and d["torch_npu"]==r.NPU
              and d["torch"]==docs[0]["torch"] and d["torch"].split("+")[0]=="2.10.0"
              and [f["step"] for f in d["frames"]]==list(c.STEPS), "worker identity")
    rows = []
    checks = 0
    for j, step in enumerate(c.STEPS):
        source = [d["frames"][j]["pairs"] for d in docs]
        count = len(source[0])
        check(1<=count<=3+c.PAIRS and all(len(s)==count for s in source), "incomplete ranks")
        measured = []
        diff = {a:{} for a in c.ARMS}
        bad = 0
        for offset, points in enumerate(zip(*source)):
            i = offset-3
            order = "AB" if i == -3 else c.order(i)
            keys = FIELDS if i == -3 else TAIL
            check(not bad, "continued after drift")
            for p in points:
                check(all(type(p[k]) is int for k in ("index","failed_ranks")), "phase types")
                check(p["index"]==i and p["order"]==order and set(p["samples"])==set(order),
                      "pair order")
                for a, record in p["samples"].items():
                    check(all(type(record[k]) in (int,float) and isfinite(record[k]) and record[k]>0 for k in ("wall","device"))
                          and type(record["extra"]) is int and record["extra"]>=0
                          and len(record["diff"])==3*len(keys), "invalid observation")
                    for field, value in zip(keys*3, record["diff"]):
                        check(type(value) is int and 0<=value<=3456*8704, "diff count")
                        checks += 1
                        if value:
                            diff[a][field] = diff[a].get(field, 0)+value
            bad = sum(any(any(rec["diff"]) for rec in p["samples"].values()) for p in points)
            check(all(p["failed_ranks"] == bad for p in points), "different ranks stopped")
            if i>=0:
                measured.append([p["samples"] for p in points])
        check(bad or len(measured)==c.PAIRS, "premature stop")
        summary = c.summarize(measured) if not bad else {"keep":False}
        rows.append(dict(step=step, diff=diff, pairs=len(measured), **summary))
    return dict(rows=rows, checks=checks, all_exact=not any(any(x["diff"].values()) for x in rows),
                eligible_for_chain=all(row["keep"] for row in rows), comm_mode=MODE,
                formal=False, accuracy=False, model_claim=False, measured_tail=True)


if __name__=="__main__":
    e.private(parent.main,plan=plan,frame=frame,inspect=inspect)()
