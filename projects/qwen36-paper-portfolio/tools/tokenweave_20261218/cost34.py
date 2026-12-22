"""First two regular pieces only. Timing the complete AR+AddRMSNorm replacement.

A consumes an in-place native AR buffer. B exchanges unrounded local inputs,
reduces the owner's three zones in the calibrated BF16 order, computes the
rank-local norm and gathers its normalized activations only. Each rank keeps
a private residual shard. No MLP, trailing piece, fallback or service claim.
"""
import argparse
from datetime import timedelta
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median
import time

import rs34 as r
from rs34 import sha,identity,check,ti,tc,HERE
import exchange34 as e

PINS={"rs34.py":"358eccd522dfe6d9c27a12a03c09059012bbff7f3f017569abb8402fed8038e9","exchange34.py":"ff90e9ea3b76ff44b39d958d4875eb25efdb3e00ebebde9eecc4c40e6a3d0e49",
      "exchange34_owner.sh":"a07bd8dab945907babca3ce1c97088a2201a1ec052b45a7e782fa0bbc4a383c2"}
SCREEN="8c783764d298d5041cc778d2eac7b65898eef5d217519b0c10153c642fb82ff3"
STEPS=tuple(s for s,l,n in r.GEOM)
ARMS="AB"
PAIRS=12
FLOOR=0.261


def plan(root,rank=None):
    f=HERE/"tw29-exchange34-audit.json"
    check(sha(f)==SCREEN and not f.is_symlink(),"screen pin")
    obj=json.loads(f.read_bytes())
    check(obj["all_exact"] and obj["controls_exact"] and obj["checks"]==128,"numerical screen")
    check(all(sha(HERE/k)==h for k,h in PINS.items()) and
          Path(e.__file__).resolve()==HERE/"exchange34.py","implementation")
    cfg=r.plan(root,rank)
    check(sha(Path(os.environ["Q38_EXCHANGE_TREE"]))==
          "1b7d5c191654b8713620329f449725e0b1207836bd812c60718303573aea82cc","calibration tree")
    inputs=cfg["capture"]
    z=dict(capture=inputs,env=cfg["env"],base=cfg["pin"],source=PINS,
           audit=SCREEN,pairs=PAIRS,minimum=FLOOR,service=False,formal=False,
           outside="identical inputs prepared, no tail, no restoration")
    z["files"]={k:sha(HERE/k) for k in ("cost34.py","cost34_owner.sh")}
    return dict(z,pin=identity(z))


def order(i):
    return ARMS if i%2==0 else ARMS[::-1]


def frame(t,dist,rank,d,n):
    # The native arm may consume its local sum buffer. Prepare each one outside the clock.
    pieces=r.parts(n)[:2]
    items=[]
    for src,res,w,gold,xres in (("o","res","w1","norm1","res1"),("down","res1","w2","norm2","res2")):
        for idx in pieces:
            ix=t.tensor(idx,dtype=t.long,device=d[src].device)
            x,skip,wgt,ref,expect=[d[k].index_select(0,ix) if k!=w else d[k]
                                    for k in (src,res,w,gold,xres)]
            q=len(idx)//4
            part=slice(rank*q,(rank+1)*q)
            items.append((x,skip,wgt,ref,expect,part))
    norm=t.ops._C_ascend.npu_add_rms_norm_bias
    def compute(arm,buffers):
        result=[]
        for x,(_,skip,wgt,ref,expect,part) in zip(buffers,items):
            if arm=="A":
                dist.all_reduce(x)
                a,_,b=norm(x,skip,wgt,None,1e-6)
            else:
                local=e.exchange(t,dist,x,rank)
                value,_,b=norm(local,skip[part],wgt,None,1e-6)
                a=x.new_empty(x.shape)
                dist.all_gather_into_tensor(a,value)
            result.append((a,b))
        return result

    def verify(arm,got):
        counts=[]
        for (a,b),(_,_,_,ref,expect,part) in zip(got,items):
            for actual,real in ((a,ref),(b,expect if arm=="A" else expect[part])):
                check(real.shape==actual.shape and actual.dtype==real.dtype==t.bfloat16,
                      "norm shape/dtype")
                counts.append(int(t.count_nonzero(actual.view(t.int16)!=real.view(t.int16)).item()))
        return counts

    start,stop=[t.npu.Event(enable_timing=True) for _ in range(2)]
    def sample(arm):
        inputs=[x[0].clone() for x in items]
        dist.barrier()
        t.npu.synchronize()
        base=t.npu.memory_allocated()
        t.npu.reset_peak_memory_stats()
        begin=time.perf_counter_ns()
        start.record()
        outputs=compute(arm,inputs)
        stop.record()
        stop.synchronize()
        wall=(time.perf_counter_ns()-begin)*1e-6
        ms=float(start.elapsed_time(stop))
        peak=t.npu.max_memory_allocated()-base
        return dict(wall=wall,device=ms,extra=peak,diff=verify(arm,outputs))
    records=[]
    for i in range(-2,PAIRS):
        records.append(dict(index=i,order=order(i),samples={a:sample(a) for a in order(i)}))
    return records


def run(root,out,pin):
    rank=int(os.environ["RANK"])
    check(out==Path(os.environ["QWEN_RUN_EVIDENCE"]).resolve()/"results" and rank in range(4)
          and int(os.environ["LOCAL_RANK"])==rank and os.environ["WORLD_SIZE"]=="4"
          and os.environ["LOCAL_WORLD_SIZE"]=="4" and os.getenv("TORCHELASTIC_RESTART_COUNT")=="0",
          "worker scope")
    ti.private(out)
    cfg=plan(root,rank)
    check(cfg["pin"]==pin and r.version("torch-npu")==r.NPU,"preflight")
    for key,value in cfg["env"].items():
        if key in ("ASCEND_RT_VISIBLE_DEVICES","HCCL_DETERMINISTIC"):
            check(os.getenv(key)==value,"runtime environment")
        elif value is None:
            os.environ.pop(key,None)
        else:
            os.environ[key]=value
    import torch as t
    import torch_npu
    from torch import distributed as dist
    from vllm_ascend.utils import bootstrap_custom_op_env,enable_custom_op
    bootstrap_custom_op_env()
    t.set_num_threads(1)
    t.npu.set_device(rank)
    check(tc.physical(rank)==rank+2,"device")
    enable_custom_op()
    doc=dict(rank=rank,physical=rank+2,pid=os.getpid(),pin=pin,torch=str(t.__version__),
             torch_npu=r.NPU,backend="hccl",frames=[])
    dist.init_process_group("hccl",init_method="env://",timeout=timedelta(seconds=150))
    try:
        doc["env"]={k:os.getenv(k) for k in tc.ENV}
        check(doc["env"]==cfg["env"] and dist.get_backend()=="hccl"
              and dist.get_world_size()==4 and dist.get_rank()==rank,"HCCL group")
        with t.no_grad():
            for f in cfg["capture"]["frames"]:
                d=ti.load(root,rank,f["step"],f["metadata"][rank])
                pairs=frame(t,dist,rank,d,f["rows"])
                doc["frames"].append(dict(step=f["step"],pairs=pairs))
                del d
    finally:
        dist.destroy_process_group()
    with (out/f"rank-{rank}.json").open("x") as fp:
        json.dump(doc,fp,sort_keys=True,allow_nan=False)


def summarize(pairs):
    times={}
    for clock in ("wall","device"):
        raw={a:[max(row[a][clock] for row in samples) for samples in pairs] for a in ARMS}
        delta=[a-b for a,b in zip(raw["A"],raw["B"])]
        ab,ba=[median(delta[j::2]) for j in (0,1)]
        times[clock]=dict(A=median(raw["A"]),B=median(raw["B"]),saved=median(delta),
                          wins=sum(v>0 for v in delta),by_order=[ab,ba],
                          keep=median(delta)>=FLOOR and min(ab,ba)>0 and sum(v>0 for v in delta)>=10)
    times["peak"]={a:max(row[a]["extra"] for samples in pairs for row in samples) for a in ARMS}
    times["keep"]=all(times[k]["keep"] for k in ("wall","device")) and times["peak"]["B"]<=times["peak"]["A"]
    return times


def inspect(cfg,docs):
    check(len(docs)==4 and len(set(d["pid"] for d in docs))==4,"owner count")
    for rank,d in enumerate(docs):
        check((d["rank"],d["physical"],d["pin"],d["env"])==(rank,rank+2,cfg["pin"],cfg["env"])
              and d["backend"]=="hccl" and d["torch_npu"]==r.NPU and d["torch"]==docs[0]["torch"]
              and [f["step"] for f in d["frames"]]==list(STEPS),"rank identity")
    stats=[]
    checks=bad=0
    for j,step in enumerate(STEPS):
        arms=[doc["frames"][j]["pairs"] for doc in docs]
        check(all(len(x)==PAIRS+2 for x in arms),"truncated")
        measured=[]
        for i in range(-2,PAIRS):
            samples=[]
            for arm in arms:
                point=arm[i+2]
                check(point["index"]==i and point["order"]==order(i)
                      and set(point["samples"])==set(ARMS),"pair schedule")
                for v in point["samples"].values():
                    check(all(isfinite(v[k]) and v[k]>0 for k in ("device","wall"))
                          and type(v["extra"]) is int and v["extra"]>=0 and len(v["diff"])==8 and
                          all(type(z) is int and 0<=z<=2688*5120 for z in v["diff"]),"invalid samples")
                    checks+=len(v["diff"])
                    bad+=sum(v["diff"])
                samples.append(point["samples"])
            if i>=0:
                measured.append(samples)
        stats.append(dict(step=step,**summarize(measured)))
    passed=not bad and all(row["keep"] for row in stats)
    return dict(checks=checks,mismatched_words=bad,all_exact=not bad,eligible_for_chain=passed,
                measured_pairs=PAIRS*len(stats),rows=stats,formal=False,accuracy=False,
                scope="four regular exchanges plus local AddNorm and AG vs native AR and full AddNorm")


def audit(root,out,pin):
    cfg=plan(root)
    check(cfg["pin"]==pin and (out.parent/"exit_code").read_text().strip()=="0","owner or pin")
    ti.private(out)
    paths=[out/f"rank-{i}.json" for i in range(4)]
    check(set(out.iterdir())==set(paths) and not any(p.is_symlink() for p in paths),"files")
    result=inspect(cfg,[json.loads(p.read_bytes()) for p in paths])
    result.update(pin=pin,rank_files=[sha(p) for p in paths])
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("candidate",type=Path)
    cli.add_argument("results",type=Path,nargs="?")
    cli.add_argument("--out",type=Path)
    cli.add_argument("--pin")
    opt=cli.parse_args()
    if opt.out:
        check(opt.pin and not opt.results,"frozen plan required")
        run(opt.candidate,opt.out,opt.pin)
    else:
        check(bool(opt.results)==bool(opt.pin),"audit plan")
        obj=audit(opt.candidate,opt.results,opt.pin) if opt.results else plan(opt.candidate)
        print(json.dumps(obj,sort_keys=True,allow_nan=False))
        if opt.results and not obj["eligible_for_chain"]:
            raise SystemExit(2)
