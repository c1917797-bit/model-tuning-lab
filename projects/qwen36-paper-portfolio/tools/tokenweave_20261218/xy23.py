"""XY-Serve §5.3 inspired offline shape search on the existing ALT22 projection.

https://arxiv.org/html/2412.18106v1#S5.SS3
This screens just one additional aligned cut per captured shape. No SmoothGEMM
kernel, nearest-shape inference, KV/GDN work, online deployment or model claim.
Plan: xy23.py CANDIDATE. Audit: xy23.py CANDIDATE OWNER/results --pin PLAN_SHA.
Run only through xy23_owner.sh with the same six arguments as alt22_owner.sh.
"""
import argparse
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median
import time
from types import ModuleType

# Initialize the frozen capture helper and tw_stream before tri_tree22 imports it.
import depth_replay as base
from depth_replay import runner, check, sha, identity, read, BURST, WARM, PAIRS, N, FIELDS
import tri21_flow
import tri_tree22

HERE=Path(__file__).resolve().parent
STACK="1224d5a8e12d7d57caa1e02688a137cf4f5190c732a678c7cc7bedb6c7c3a1f9"
LEAN="bb5a966e8f73514189bb654124d3f8f33653ac382bca25b27009bd9e0a8b258d"
SOURCES={
    "depth_replay.py":"fa22992e807192a96f3af5a83443f6f5500e1d6589859ec098eaf3a03e5fdc9d",
    "depth_owner.sh":"0e8ea43ad14dc89011cff12080540880079f30ff4f9819d3d3781997023f8534",
    "tri21_flow.py":"11fc3729fd2e4e7ee607632e1d7d633fb6fea10634d88a39af5c73cd5264c310",
    "tri_tree22.py":"49e20db8f3043b6a8672dddc0e346bbcbccad7c4bccf994376e24f4495668aa2",
}
FRAMES=[(17,3,7184),(35,2,7200),(48,19,7722),(55,14,7218)]
ARMS=("A","B")


def deployed():
    # Q38_VARIANT binds the original depth-six capture loader only. Both arms
    # run one identical, independently sealed production compute function.
    folder=Path(os.environ["Q38_VARIANT"]).resolve(strict=True).parent/"tw22stack"
    manifest=folder/"LEAN_VARIANT.json"
    check(folder.is_dir() and not folder.is_symlink() and not manifest.is_symlink(),"stack path")
    data=manifest.read_bytes()
    check(sha256(data).hexdigest()==STACK,"stack manifest drift")
    doc=json.loads(data)
    pins=doc["files"]
    check(doc["alt_base"]==base.VARIANT_PIN and doc["internal_residual_edges"]==62
          and doc["measure_host_depth"]==2 and doc["restore"]=="select"
          and pins["tw_stream.py"]==sha(base.control.__file__)
          and pins["tw_lean.py"]==LEAN,"wrong ALT stack")
    for name,pin in pins.items():
        path=folder/name
        check(path.is_file() and not path.is_symlink() and sha(path)==pin,"drift "+name)
    path=folder/"tw_lean.py"
    source=path.read_bytes()
    check(sha256(source).hexdigest()==LEAN,"compute drift")
    flow=ModuleType("xy23_lean")
    flow.__file__=str(path)
    exec(compile(source,str(path),"exec"),vars(flow))
    check(flow.reference is base.control and flow.RESTORE=="select","reference binding")
    return flow


def layout(flow,n):
    check(n in {f[2] for f in FRAMES},"unprofiled shape")
    # 384 is lcm(12,128,192). Take just one step to shorten the exposed
    # tail by 768 rows without reducing any third piece below 1536.
    base_k=tri21_flow.width(n)
    out={}
    for arm,k in zip(ARMS,(base_k,base_k+384)):
        check(k%384==0 and n-2*k>=1536,"small tail")
        rows,inv=flow.permutations(n,k)
        check([rows[j] for j in inv]==list(range(n)),"inverse")
        lost,cross=tri_tree22.compare(n,rows,k)
        check(lost==0,"K64 zone mismatch")
        out[arm]=dict(k=k,pieces=[k,k,n-2*k],rows_examined=n,crossing_rows=cross,
                      mismatches=lost,order_sha256=identity([rows,inv]))
    check(out["A"]["crossing_rows"]==out["B"]["crossing_rows"],"crossing rows")
    return out


def sequence(i):
    return list(ARMS if (i-WARM)%2==0 else ARMS[::-1])


def plan(root,rank=None):
    prev,frames=base.plan(root,rank)
    check(runner.FRAMES==FRAMES and (BURST,WARM,PAIRS,N)==(6,2,12,14)
          and FIELDS==("res2","norm2","q"),"wrong protocol")
    for module in (base,tri21_flow,tri_tree22):
        check(Path(module.__file__).resolve()==HERE/(module.__name__+".py"),"library path")
    for name,pin in SOURCES.items():
        check(sha(HERE/name)==pin,"protocol drift "+name)
    flow=deployed()
    sources={**prev["sources"],**SOURCES,**{f:sha(HERE/f) for f in ("xy23.py","xy23_owner.sh")}}
    cfg=dict(prev,sources=sources,stack_sha256=STACK,compute_sha256=LEAN,
             arms=list(ARMS),host_depth=2,residual_boundary="pieces_to_pieces",
             conditional_on_k64=True,order=[sequence(i) for i in range(N)],
             layouts={str(n):layout(flow,n) for _,_,n in FRAMES},
             stage="offline_selection_only",model_claim=False,
             gate=dict(min_wins_per_clock=7,positive_median_by_order=True,
                       positive_paired_median=True,no_regular_peak_growth=True))
    cfg.pop("pin")
    cfg["pin"]=identity(cfg)
    return cfg,frames


def prepare(t,d,stream,flow,desc):
    n=len(d["x"])
    k=desc["k"]
    order=flow.indices(t,d["x"].device,n,k)
    idx,inv=order
    check(identity([idx.cpu().tolist(),inv.cpu().tolist()])==desc["order_sha256"],
          "device permutation drift")
    # Model the upstream AddNorm2 producer with three distinct, contiguous
    # allocations on the consumer stream. No preparation occurs in a timer.
    t.npu.synchronize()
    try:
        with t.npu.stream(stream):
            chunks=tuple(t.index_select(d["res"],0,x) for x in (idx[:k],idx[k:2*k],idx[2*k:]))
    finally:
        t.npu.synchronize()
    edge=flow.ResidualPieces(chunks,stream,order,k)
    return dict(d,res=edge,packed_in=True,packed_out=True),order,k


def test_frame(t,dist,d,stream,norm):
    flow=deployed()
    cuts=layout(flow,len(d["x"]))
    inputs={a:prepare(t,d,stream,flow,cuts[a]) for a in ARMS}
    result=dict(layout=cuts,compute_sha256=LEAN,trace={},samples=[])

    def ar(y):
        dist.all_reduce(y)
        return y

    def sample(arm,retain):
        state,order,k=inputs[arm]
        def call():
            return flow.compute(t,state,ar,norm,order,k,stream)
        dist.barrier()
        t.npu.synchronize()
        t.npu.reset_peak_memory_stats()
        start=t.npu.memory_allocated()
        stamp=time.perf_counter_ns()
        saved,ms=base.burst(t,call,2,retain)
        wall=(time.perf_counter_ns()-stamp)*1e-6
        peak=t.npu.max_memory_allocated()-start
        bad=[]
        for out in saved:
            logical=flow.logical_residual(t,out["res2"],stream,order,k)
            bad.append(runner.failed(t,dict(out,res2=logical),d,FIELDS))
        flag=t.tensor([int(not any(bad))],dtype=t.int32,device=d["x"].device)
        return dict(burst_ms=ms,wall_ms=wall,base=start,peak=peak,failed=bad),int(ar(flag).item())==4

    # A full retained burst is verified before either arm is timed normally.
    # Normal bursts check their last return, keeping the real two-entry queue.
    for i in range(-1,N):
        record=result["trace"]
        if i>=0:
            record={}
            result["samples"].append(dict(order=sequence(i),values=record))
        for arm in (ARMS if i<0 else sequence(i)):
            record[arm],ok=sample(arm,i<0)
            if not ok:
                return result
    result["complete"]=True
    return result


def compare(times):
    a,b=times
    delta=[x-y for x,y in zip(a,b)]
    wins=sum(x>0 for x in delta)
    by_order={name:median(delta[i::2]) for i,name in enumerate(("AB","BA"))}
    return dict(median_ms={"A":median(a),"B":median(b)},paired_ms_saved=median(delta),
                median_time_reduction_pct=100*(1-median(b)/median(a)),wins=wins,
                paired_ms_saved_by_order=by_order,paired_ms=delta,
                promising=wins>=7 and median(delta)>0 and min(by_order.values())>0)


def summarize(geom,workers,cuts):
    step,layer,n=geom
    check(len(workers)==4,"ranks")
    for w in workers:
        check((w["step"],w["layer"],w["rows"])==geom and w["layout"]==cuts
              and w["compute_sha256"]==LEAN and w.get("complete") is True
              and len(w["samples"])==N,"frame or coverage")
        for i,row in enumerate([dict(order=list(ARMS),values=w["trace"])]+w["samples"],-1):
            check(row["order"]==(list(ARMS) if i<0 else sequence(i))
                  and set(row["values"])==set(ARMS),"order or missing arm")
            for value in row["values"].values():
                base.valid(value,BURST if i<0 else 1)
                ms=value["wall_ms"]
                check(type(ms) in (float,int) and isfinite(ms) and ms>0,"invalid wall timing")

    def worst(i,a,field):
        return max(w["samples"][i]["values"][a][field] for w in workers)
    def clock(field):
        return compare([[worst(i,a,field)/BURST for i in range(WARM,N)] for a in ARMS])
    device,wall=clock("burst_ms"),clock("wall_ms")
    peaks={a:max(worst(i,a,"peak") for i in range(WARM,N)) for a in ARMS}
    retained={a:max(w["trace"][a]["peak"] for w in workers) for a in ARMS}
    eligible=device["promising"] and wall["promising"] and peaks["B"]<=peaks["A"]
    return dict(step=step,layer=layer,rows=n,device=device,wall=wall,layout=cuts,
                regular_peak_bytes=peaks,retained_peak_bytes=retained,
                peak_bytes_saved=peaks["A"]-peaks["B"],candidate_for_holdout=eligible)


def audit(root,out,pin):
    cfg,_=plan(root)
    check(cfg["pin"]==pin,"plan changed")
    runner.tw_inputs.private(out)
    check((out.parent/"exit_code").read_text().strip()=="0","owner exit")
    paths=[out/f"rank-{i}.json" for i in range(4)]
    check(set(out.iterdir())==set(paths) and all(p.is_file() and not p.is_symlink() for p in paths),
          "output files")
    reports=[read(p) for p in paths]
    for i,r in enumerate(reports):
        check((r["rank"],r["physical"])==(i,i+2) and r["config"]==cfg
              and len(r["frames"])==len(FRAMES),"rank or source mismatch")
    rows=[summarize(g,[r["frames"][i] for r in reports],cfg["layouts"][str(g[2])])
          for i,g in enumerate(FRAMES)]
    count=len(rows)*4*len(ARMS)*len(FIELDS)
    return dict(config=cfg,ranks_sha256=[sha(p) for p in paths],frames=rows,
                retained_bf16_checks=count*BURST,timed_tail_bf16_checks=count*N,
                exact_output_checks=count*(BURST+N),holdout_required=True,
                holdout_complete=False,model_claim=False,online_policy_changed=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate",type=Path)
    p.add_argument("results",type=Path,nargs="?")
    p.add_argument("--out",type=Path)
    p.add_argument("--pin")
    args=p.parse_args()
    if args.out:
        check(args.pin and not args.results,"run requires a frozen plan")
        runner.plan=plan
        runner.test_frame=test_frame
        runner.run(args.candidate,args.out,args.pin)
    else:
        check(bool(args.results)==bool(args.pin),"audit requires a frozen plan")
        obj=audit(args.candidate,args.results,args.pin) if args.results else plan(args.candidate)[0]
        print(json.dumps(obj,sort_keys=True,allow_nan=False))
