"""Compare S79 service FLA with head-major single / serialized / parallel calls.

The S79 layer's six inputs are reconstructed at actual strides. A is the
installed device adapter, H the fixed HHK layout, S and P use two disjoint
2:6 groups. All invocations run the entire temporal extent of every state.
"""
import argparse
import ctypes
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import FunctionType

from fla94 import p, dataset, need

ARMS="AHSP"
ORDER=("AHPS","HASP","SPHA","PSAH")
PLAN=dict(p.PLAN,stage="S122",steps=[531,563],order=list(ORDER),arms=ARMS,
          heads=[4,12],group=[2,6],layout="BNSD",min_us=87,chunk=64,formal=False)


def specs(meta):
    n=meta["cu"][-1]
    shapes=[[1,n,4,128],[1,n,4,128],[1,n,12,128],[1,n,12],[1,n,12],
            [len(meta["cu"])-1,12,128,128]]
    need([meta[x]["shape"] for x in p.INPUT]==shapes and
         all(meta[x]["stride"][1:]==[128,n*128,1] for x in ("q","k","v")),
         "expected head-major storage")
    need([meta[x]["dtype"] for x in p.INPUT]==
         ["torch."+("float32" if i in (3,5) else "bfloat16") for i in range(6)],"dtype")


def by_heads(t,norm,op,preb,scale,side,arm,q,k,v,g,beta,h):
    # S79 has dense H,T,D storage under a T,H,D view. Normalize on the
    # last dimension as in the validated HHK path. State is [N,H,V,K].
    qa=norm(q.transpose(1,2).contiguous()).contiguous()
    ka=norm(k.transpose(1,2).contiguous()).contiguous()
    va=v.transpose(1,2).contiguous()
    state=h.transpose(-1,-2).contiguous()

    def whole(i,j):
        lo,hi=3*i,3*j
        out,last,*_=op(qa[:,i:j],ka[:,i:j],va[:,lo:hi],
              g[:,:,lo:hi].contiguous(),beta[:,:,lo:hi].contiguous(),
              initial_state=state[:,lo:hi].contiguous(),output_final_state=True,
              chunk_size=64,cu_seqlens=preb.cu_seqlens_host,
              chunk_indices=preb.chunk_indices_chunk64_host,scale=scale,
              layout="BNSD",use_exp2=False,use_qk_l2norm_in_kernel=False,
              allow_neg_eigval=False,disable_recompute=True,state_v_first=False)
        return out,last

    if arm=="H":
        out,last=whole(0,4)
        return out,last.transpose(-1,-2).contiguous()
    need(arm in ("S","P"),"group mode")
    if arm=="S":
        left=whole(0,2)
        right=whole(2,4)
    else:
        main=t.npu.current_stream()
        side.wait_stream(main)
        # Bind both directions of the handoff, including storage reuse on
        # side after cat. No device synchronization inside a timed call.
        try:
            with t.npu.stream(side):
                right=whole(2,4)
            left=whole(0,2)
        finally:
            main.wait_stream(side)
    try:
        out=t.cat([left[0],right[0]],dim=2)
        last=t.cat([left[1],right[1]],dim=1)
    finally:
        if arm=="P":
            side.wait_stream(main)
    return out,last.transpose(-1,-2).contiguous()


def verdict(initial,warm,blocks):
    need(set(initial)==set(ARMS),"preflight coverage")
    for counts in initial.values():
        need(len(counts)==4 and all(len(c)==2 and all(type(x) is int and x>=0 for x in c)
                                    for c in counts),"initial counts")
    need(initial["A"]==[[0,0]]*4,"native differs from S79")
    if any(any(c) for v in initial.values() for c in v):
        need(not warm and not blocks,"timed after drift")
        return dict(exact=False,advance=False)
    need(len(warm)==2 and len(blocks)==12,"coverage")
    exact=True
    for series in (warm,blocks):
        for i,b in enumerate(series):
            need("".join(y["arm"] for y in b)==ORDER[i%4],"order")
            for y in b:
                need(type(y["peak"]) is int and y["peak"]>=0 and all(
                    type(y[k]) in (int,float) and isfinite(y[k]) and y[k]>0
                    for k in ("wall","device")),"clock or peak")
                need(len(y["same"])==4 and all(len(x)==2 and all(type(v) is bool for v in x)
                                              for x in y["same"]),"check inventory")
                exact=exact and all(all(x) for x in y["same"])
    tab=[{x["arm"]:x for x in row} for row in blocks]
    speed={}
    for clock in ("wall","device"):
        times={a:median(r[a][clock] for r in tab) for a in ARMS}
        pairs={}
        for src,dst in ("AH","AP","HP","SP","HS"):
            gains=[r[src][clock]-r[dst][clock] for r in tab]
            order=[list(row).index(src)<list(row).index(dst) for row in tab]
            need(sum(order)==6,"unbalanced comparison")
            pairs[src+dst]=dict(saved=median(gains),wins=sum(x>0 for x in gains),
                min_order=min(median(x for x,b in zip(gains,order) if b==v) for v in (False,True)))
        speed[clock]=dict(us=times,pairs=pairs)
    peak={a:max(r[a]["peak"] for r in tab) for a in ARMS}
    tests=[s["pairs"][k] for s in speed.values() for k in ("AP","HP")]
    advance=exact and peak["P"]<=min(peak["A"],peak["H"]) and all(
        v["saved"]>=PLAN["min_us"] and v["wins"]>=7 and v["min_order"]>0 for v in tests)
    return dict(exact=exact,advance=advance,peak=peak,**speed)


def bench(t,gdn,builder,device,row,paths):
    from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd
    meta=paths[0][1]
    specs(meta)
    preb=builder(None,t.tensor(meta["cu"],dtype=t.int64,device="cpu"),device,
                 build_device_metadata=False)
    need(preb.keep_meta is None and list(preb.cu_seqlens_host)==meta["cu"] and
         list(preb.chunk_indices_chunk64_host)==meta["chunks"],"chunk layout")
    op=gdn._get_fla_gdn_prefill_op()
    need(op is not None,"native FLA not installed")
    raw=[p.materialize(t,device,folder,info) for folder,info in paths]
    side=t.npu.Stream()
    need(side!=t.npu.current_stream(),"missing side stream")
    def run(arm,x):
        if arm=="A":
            return gdn.DeviceOperator.fla_gdn_prefill(q=x[0],k=x[1],v=x[2],g=x[3],beta=x[4],
                initial_state=x[5],scale=meta["scale"],prebuilt_meta=preb,fused_fwd=op)
        return by_heads(t,l2norm_fwd,op,preb,meta["scale"],side,arm,*x)
    def compare(outputs):
        return [p.compare(t,y,info) for y,(_,info) in zip(outputs,paths,strict=True)]
    native=[run("A",x) for x in raw]
    need(compare(native)==[[True,True]]*4,"native vs service")
    initial={"A":[[0,0] for _ in paths]}
    for arm in "HSP":
        outputs=[run(arm,x) for x in raw]
        counts=[[int(t.count_nonzero(a.contiguous().view(dtype)!=b.contiguous().view(dtype)).item())
                for a,b,dtype in zip(y,z,(t.int16,t.int32),strict=True)]
                for y,z in zip(native,outputs,strict=True)]
        need(compare(outputs)==[[n==0 for n in pair] for pair in counts],"bit counts")
        initial[arm]=counts
        del outputs
    del native
    def trial(arm,i):
        j=i%4
        args=raw[j:]+raw[:j]
        a,b=[t.npu.Event(enable_timing=True) for _ in range(2)]
        t.npu.synchronize()
        base=int(t.npu.memory_allocated())
        t.npu.reset_peak_memory_stats()
        start=perf_counter_ns()
        a.record()
        outputs=[run(arm,x) for x in args]
        b.record()
        b.synchronize()
        us=(perf_counter_ns()-start)/4000.
        peak=int(t.npu.max_memory_allocated())-base
        return dict(arm=arm,wall=us,device=a.elapsed_time(b)*250.,peak=peak,
                    same=compare(outputs[-j:]+outputs[:-j]))
    warm,blocks=[],[]
    if not any(any(c) for v in initial.values() for c in v):
        for series,size in ((warm,2),(blocks,12)):
            for i in range(size):
                series.append([trial(a,i) for a in ORDER[i%4]])
    t.npu.synchronize()
    need(all(p.compare_input(t,x,info) for x,(_,info) in zip(raw,paths,strict=True)),"mutation")
    return dict(step=row["step"],initial=initial,frames=[a.name for a,_ in paths],
                warm=warm,blocks=blocks,unchanged=True,op=op.__module__+"."+op.__name__,
                **verdict(initial,warm,blocks))


def audit(data,folder,rank,pin):
    frames=dataset(folder,pin,rank)
    need(data["plan"]==PLAN and data["rank"]==rank and data["physical"]==rank+2
         and data["events"]==pin and len(data["cases"])==2 and data["formal"] is False
         and data["numerical_gate_passed"] is False and data["torch"].split("+")[0]=="2.10.0"
         and data["torch_npu"].split("+")[0]=="2.10.0.post7", "run binding")
    cases=[]
    for rec,(row,paths) in zip(data["cases"],frames,strict=True):
        decision=verdict(rec["initial"],rec["warm"],rec["blocks"])
        need(rec["step"]==row["step"] and rec["frames"]==[x.name for x,_ in paths]
             and rec["initial"]["A"]==[[0,0]]*4 and rec["unchanged"] is True
             and all(rec[k]==v for k,v in decision.items()) and rec["op"].startswith("fla_npu."),
             "evidence mismatch")
        for diff,(_,meta) in zip(rec["initial"]["P"],paths,strict=True):
            need(diff[0]<=meta["out"]["bytes"]//2 and diff[1]<=meta["last"]["bytes"]//4, "count")
        cases.append(dict(step=row["step"],op=rec["op"],initial=rec["initial"],**decision))
    need(data["exact"] is all(x["exact"] for x in cases), "verdict")
    return dict(rank=rank,physical=rank+2,exact=data["exact"],cases=cases,
                advance=all(x["advance"] for x in cases),formal=False)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("rank", type=int, choices=range(4))
    parser.add_argument("pin")
    parser.add_argument("--inspect",action="store_true")
    parser.add_argument("--audit",type=Path)
    args=parser.parse_args()
    fields=args.folder,args.rank,args.pin
    if args.inspect:
        print([row["step"] for row,_ in dataset(args.folder,args.pin,args.rank)])
        return 0
    if args.audit:
        print(json.dumps(audit(json.loads(p.read(args.audit)),*fields),sort_keys=True,allow_nan=False))
        return 0
    need(os.environ.get("ASCEND_RT_VISIBLE_DEVICES")==str(args.rank)
         and os.environ.get("QWEN_RUN_EVIDENCE"), "single owner")
    run=FunctionType(p.run.__code__,dict(vars(p),dataset=dataset,bench=bench,PLAN=PLAN))
    acl=ctypes.CDLL("libascendcl.so")
    read=acl.aclGetRecentErrMsg
    read.restype=ctypes.c_char_p
    try:
        result=run(*fields)
    except RuntimeError:
        msg=read()
        if msg:
            with (Path(os.environ["QWEN_RUN_EVIDENCE"])/"recent-error.txt").open("xb") as f:
                f.write(msg)
        raise
    audit(result,*fields)
    print(json.dumps(result,allow_nan=False,sort_keys=True))
    return 0 if result["exact"] else 2


if __name__=="__main__":
    raise SystemExit(main())
