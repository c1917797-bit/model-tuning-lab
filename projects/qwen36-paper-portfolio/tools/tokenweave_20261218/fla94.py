"""S94. Fuse Q/K normalization into the installed FLA prefill call.

Use the S79 real mixed GDN frames, S80 reader and original state ABI. Stop
before timing a geometry if any final state or output differs from service.
"""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns
from types import FunctionType

import piece80 as p
from piece80 import need

HERE = Path(__file__).resolve().parent
PARENT = "a2b52a38f6852ba1a640e2c69a783d5ef4be3e355a781616f85fd096fba6b1fa"
PLAN = dict(p.PLAN, scope="mixed", group_steps=[531,563], chunk_size=64,
            layout="BNSD", threshold_us=87, runtime="fused QK L2", strong_gate=True)


def dataset(folder,pin,rank):
    need(Path(p.__file__).resolve()==HERE/"piece80.py", "wrong reader")
    p.read(HERE/"piece80.py", PARENT)
    frames=[(r,x) for r,x in p.dataset(folder,pin,rank) if r["group"]=="mixed"]
    need([r["step"] for r,_ in frames]==PLAN["group_steps"] and
         [list(x[0][1]["cu"]) for _,x in frames]==[[0,7168],[0,3584,7168]], "geometry")
    return frames


def fused(t,op,preb,scale,q,k,v,g,beta,h):
    need(preb.keep_meta is None, "masked segment")
    a,b,c = (x.contiguous().transpose(1,2).contiguous() for x in (q,k,v))
    y,final,*_ = op(a,b,c,g.to(t.float32).contiguous(),beta.to(v.dtype).contiguous(),
        initial_state=h.contiguous().transpose(-1,-2).contiguous(),
        output_final_state=True,chunk_size=64,cu_seqlens=preb.cu_seqlens_host,
        chunk_indices=preb.chunk_indices_chunk64_host,scale=scale,layout="BNSD",
        use_exp2=False,use_qk_l2norm_in_kernel=True,allow_neg_eigval=False,
        disable_recompute=True,state_v_first=False)
    return y,final.transpose(-1,-2).contiguous()


def verdict(initial, warm, blocks):
    need(len(initial)==4 and all(len(a)==2 and all(type(x) is int and x>=0 for x in a)
                                for a in initial), "initial comparisons")
    if any(any(x) for x in initial):
        need(not warm and not blocks, "timed after drift")
        return dict(exact=False,advance=False)
    need(len(warm)==2 and all("".join(x["mode"] for x in pair)==p.order(i)
                              for i,pair in enumerate(warm)), "warm order")
    checks=[row for pair in warm for r in pair for row in r["exact"]]
    need(len(checks)==16 and all(len(v)==2 and all(type(x) is bool for x in v) for v in checks),
         "warm coverage")
    summary=p.summarize(blocks)
    exact=not summary["unequal"] and all(all(v) for v in checks)
    ok=exact
    for name in ("wall","device"):
        row=summary[name]
        row["fused_us"]=row.pop("graph_us")
        ok=ok and row["saved_us"]>=87 and row["wins"]>=7 and row["min_order_us"]>0
    return dict(exact=exact,advance=ok,timing=summary)


def bench(t,gdn,builder,device,row,paths):
    meta=paths[0][1]
    preb=builder(None,t.tensor(meta["cu"],dtype=t.int64,device="cpu"),device,
                 build_device_metadata=False)
    need(preb.keep_meta is None and list(preb.cu_seqlens_host)==meta["cu"]
         and list(preb.chunk_indices_chunk64_host)==meta["chunks"], "chunk layout")
    op=gdn._get_fla_gdn_prefill_op()
    need(op is not None, "native FLA not installed")
    def original(q,k,v,g,beta,h):
        return gdn.DeviceOperator.fla_gdn_prefill(q=q,k=k,v=v,g=g,beta=beta,
            initial_state=h,scale=meta["scale"],prebuilt_meta=preb,fused_fwd=op)
    def candidate(*x):
        return fused(t,op,preb,meta["scale"],*x)
    data=[p.materialize(t,device,folder,info) for folder,info in paths]
    def checks(outputs):
        return [p.compare(t,y,info) for y,(_,info) in zip(outputs,paths,strict=True)]
    native=[original(*x) for x in data]
    reference=checks(native)
    need(reference==[[True,True]]*4, "native vs service")
    other=[candidate(*x) for x in data]
    check=checks(other)
    changed=[]
    for a,b in zip(native,other,strict=True):
        need(a[0].dtype==t.bfloat16 and a[1].dtype==t.float32,"output dtype")
        changed.append([int(t.count_nonzero(x.contiguous().view(dtype)!=y.contiguous().view(dtype)).item())
                        for x,y,dtype in zip(a,b,(t.int16,t.int32),strict=True)])
    need(check==[[n==0 for n in pair] for pair in changed],"hash and bit count disagree")
    del native,other
    def trial(mode,i):
        f=original if mode=="A" else candidate
        j=i%4
        args=data[j:]+data[:j]
        a=t.npu.Event(enable_timing=True)
        b=t.npu.Event(enable_timing=True)
        t.npu.synchronize()
        tic=perf_counter_ns()
        a.record()
        outputs=[f(*x) for x in args]
        b.record()
        b.synchronize()
        wall=(perf_counter_ns()-tic)/4000
        return dict(mode=mode,wall_us=wall,device_us=a.elapsed_time(b)*250.,
                    exact=checks(outputs[-j:]+outputs[:-j]))
    warm,blocks=[],[]
    if not any(any(x) for x in changed):
        warm=[[trial(m,i) for m in p.order(i)] for i in range(PLAN["warm_blocks"])]
        blocks=[[trial(m,i) for m in p.order(i)] for i in range(PLAN["blocks"])]
    need(all(p.compare_input(t,x,info) for x,(_,info) in zip(data,paths,strict=True)),"mutation")
    return dict(step=row["step"],native=reference,changed=changed,frames=[a.name for a,_ in paths],
                warm=warm,blocks=blocks,unchanged=True,op=op.__module__+"."+op.__name__,
                **verdict(changed,warm,blocks))


def audit(data,folder,rank,pin):
    frames=dataset(folder,pin,rank)
    need(data["plan"]==PLAN and data["rank"]==rank and data["physical"]==rank+2
         and data["events"]==pin and len(data["cases"])==2 and data["formal"] is False
         and data["numerical_gate_passed"] is False and data["torch"].split("+")[0]=="2.10.0"
         and data["torch_npu"].split("+")[0]=="2.10.0.post7", "run binding")
    cases=[]
    for rec,(row,paths) in zip(data["cases"],frames,strict=True):
        decision=verdict(rec["changed"],rec["warm"],rec["blocks"])
        need(rec["step"]==row["step"] and rec["frames"]==[x.name for x,_ in paths]
             and rec["native"]==[[True,True]]*4 and rec["unchanged"] is True
             and all(rec[k]==v for k,v in decision.items()) and rec["op"].startswith("fla_npu."),
             "evidence mismatch")
        for diff,(_,meta) in zip(rec["changed"],paths,strict=True):
            need(diff[0]<=meta["out"]["bytes"]//2 and diff[1]<=meta["last"]["bytes"]//4, "count")
        cases.append(dict(step=row["step"],op=rec["op"],changed=rec["changed"],**decision))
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
    result=run(*fields)
    audit(result,*fields)
    print(json.dumps(result,allow_nan=False,sort_keys=True))
    return 0 if result["exact"] else 2


if __name__=="__main__":
    raise SystemExit(main())
