"""XY-Serve §5 inspired selective reads/writes on retained Qwen3.8 mixed frames.

A is the pinned three-piece ALT chain. C folds Q output placement into a
single native concatenate over disjoint contiguous runs. B additionally
performs selective O input packing by contiguous runs. An independent D
terminal-GEMM probe uses native bmm(out=...) directly into affine views.
No custom kernel, global padding, weight change, service or model claim.
"""
import argparse
from hashlib import sha256
import json
from math import gcd,isfinite
from pathlib import Path
import time
from types import FunctionType, ModuleType

import hyper24 as replay
from hyper24 import xy, base, runner, check, sha, identity, HERE, BURST, FIELDS, FRAMES, N, WARM

ARMS=("A","C","B")
PINS={**replay.PINS,"hyper24.py":"6420b435d5204258f20e2adaf358ac5aad6099d17a026ed5472b65040eb37b3d"}
MIN_MS=0.261


def mapping(flow,n,k):
    """Three pieces of twelve runs. No assumption of equal tail heights."""
    check(0<2*k<n and k%12==0,"geometry")
    m=k//12
    zones=[(n*j+11)//12 for j in range(13)]
    logical=[]
    physical=[[],[],[]]
    used=[0,0,0]
    for j in range(12):
        start,end=zones[j:j+2]
        for piece,size in enumerate((m,m,end-start-2*m)):
            check(size>0,"empty run")
            logical.append([piece,used[piece],size])
            physical[piece].append([start,size])
            used[piece]+=size
            start+=size
    check(used==[k,k,n-2*k],"wrong split")
    order,inverse=flow.permutations(n,k)
    rows=[r for piece in physical for start,size in piece for r in range(start,start+size)]
    check(rows==order and [rows[i] for i in inverse]==list(range(n)),"selector drift")
    offsets=[0,k,2*k]
    destinations=[row for i,start,height in logical
                  for row in range(offsets[i]+start,offsets[i]+start+height)]
    check(destinations==inverse,"inverse drift")
    # Advancing 12/gcd(n,12) zones gives exactly n/gcd(n,12) physical
    # rows. Runs of each congruence class have the same valid row count.
    count=gcd(n,12)
    period=12//count
    jobs=[]
    for i,runs in enumerate(physical):
        for j in range(period):
            start,height=runs[j]
            _,src,_=logical[3*j+i]
            hop=sum(v[1] for v in runs[:period])
            stride=n//count
            for b in range(count):
                pos=j+b*period
                check(runs[pos]==[start+b*stride,height] and
                      logical[3*pos+i]==[i,src+b*hop,height],"affine closure")
            jobs.append([i,src,start,height,hop,stride,count])
    check(sum(v[3]*v[6] for v in jobs)==n,"unwritten row")
    return dict(logical=logical,physical=physical,jobs=jobs,rows=n,k=k,
                selector_sha=identity([rows,inverse]),virtual_rows=0)


def gather(t,x,spans):
    return t.cat([x.narrow(0,start,size) for start,size in spans],dim=0)


def scatter(t,parts,spans):
    return t.cat([parts[i].narrow(0,start,size) for i,start,size in spans],dim=0)


def transformed(ctrl,route,arm):
    check(arm in ("B","C"),"unknown chain")
    raw=Path(ctrl.__file__).read_bytes()
    check(sha256(raw).hexdigest()==xy.LEAN,"source changed")
    source=raw.decode()
    old='            if packed_out and key == "res2":'
    new='''            if key == "q":
                out[key] = scatter(t,[piece[name] for piece in pending],route["logical"])
                for piece in pending:
                    del piece[name]
                continue
'''
    check(source.count(old)==1,"write anchor")
    source=source.replace(old,new+old)
    if arm=="B":
        old='            x = t.index_select(d["x"], 0, select)'
        check(source.count(old)==1,"read anchor")
        source=source.replace(old,'            x = gather(t,d["x"],route["physical"][i])')
    flow=ModuleType("smooth25_"+arm)
    vars(flow).update(route=route,gather=gather,scatter=scatter)
    exec(compile(source,"<smooth25."+arm+">","exec"),vars(flow))
    check(flow.reference is ctrl.reference and flow.RESTORE=="select","binding")
    return flow,sha256(source.encode()).hexdigest()


def programs(layout):
    ctrl=xy.deployed()
    route=mapping(ctrl,layout["rows_examined"],layout["k"])
    check(route["selector_sha"]==layout["order_sha256"],"wrong row permutation")
    flows,pins={"A":ctrl},{"A":xy.LEAN}
    for arm in ("C","B"):
        flows[arm],pins[arm]=transformed(ctrl,route,arm)
    return flows,pins,route


def plan(root,rank=None):
    prev,frames=xy.plan(root,rank)
    check(Path(__file__).resolve()==HERE/"smooth25.py" and
          Path(replay.__file__).resolve()==HERE/"hyper24.py" and
          tuple(runner.tw_stream.FIELDS)==replay.ALL_FIELDS and replay.ARMS==ARMS,"runner drift")
    for f,h in PINS.items():
        check(sha(HERE/f)==h,"source drift "+f)
    layouts={n:x["A"] for n,x in prev["layouts"].items()}
    ctrl=xy.deployed()
    routes={n:mapping(ctrl,int(n),d["k"]) for n,d in layouts.items()}
    _,pins,_=programs(next(iter(layouts.values())))
    check(len(set(pins.values()))==3,"distinct candidates")
    cfg=dict(prev,stage="selective_runs_and_strided_bmm",layouts=layouts,arms=list(ARMS),
             order=[replay.sequence(i) for i in range(N)],runs=routes,k_unchanged_in_chain=True,
             direct_probe_only=True,variant_sha256=pins,full_fields=list(replay.ALL_FIELDS),
             minimum_screen_ms=MIN_MS,model_claim=False,online_policy_changed=False)
    cfg["sources"].update({f:sha(HERE/f) for f in ("hyper24.py","smooth25.py","smooth25_owner.sh")})
    cfg.pop("pin")
    cfg["pin"]=identity(cfg)
    return cfg,frames


def direct(t,pieces,w,route,verify=False):
    """Bind the final logical address of each batched product, including edges."""
    width,depth=w.shape
    out=pieces[0].new_empty((route["rows"],width))
    if verify:
        out.fill_(float("nan"))
    for i,src,start,height,hop,stride,count in route["jobs"]:
        x=pieces[i]
        a=x.as_strided((count,height,depth),(hop*depth,depth,1),
                       x.storage_offset()+src*depth)
        dst=out.as_strided((count,height,width),(stride*width,width,1),start*width)
        y=t.bmm(a,w.t().expand(count,-1,-1),out=dst)
        if verify:
            check(y is dst and y.data_ptr()==out.data_ptr()+start*width*out.element_size()
                  and tuple(y.shape)==(count,height,width) and
                  y.stride()==(stride*width,width,1),"bmm output rebound")
    return out


def terminal(t,dist,d,order,route,accept):
    """Untimed ABI and bit equality gate. No fallback is credited to D."""
    k,n=route["k"],route["rows"]
    parts=t.index_select(d["norm2"],0,order[0]).split((k,k,n-2*k))
    w=d["wq"]
    check(all(p.is_contiguous() for p in parts) and len(parts)==3,"packed inputs")
    def reference():
        q=t.cat([t.nn.functional.linear(x,w) for x in parts],0)
        return t.index_select(q,0,order[1])
    def probe():
        return direct(t,parts,w,route)
    t.npu.synchronize()
    ref_bad=runner.failed(t,dict(q=reference()),d,("q",))
    check(accept(ref_bad),"terminal reference")
    # Only the standalone probe can be rejected without ending the two
    # independent run-mapping experiments. Fatal device errors propagate.
    info=dict(width=w.shape[0],jobs=len(route["jobs"]),reference=ref_bad,samples=[])
    try:
        got=direct(t,parts,w,route,True)
        bad=runner.failed(t,dict(q=got),d,("q",))
        info["mismatches"]=int((got.view(t.int16)!=d["q"].view(t.int16)).sum().item())
        del got
        info["failed"]=bad
    except (NotImplementedError,RuntimeError) as exc:
        t.npu.synchronize()
        info["unsupported"]=str(exc).splitlines()[0][:220]
        bad=["unsupported"]
    info["all_exact"]=accept(bad)
    if not info["all_exact"]:
        return info
    for i in range(N):
        sample={}
        for name in xy.sequence(i):
            dist.barrier()
            t.npu.synchronize()
            t.npu.reset_peak_memory_stats()
            allocated=t.npu.memory_allocated()
            stamp=time.perf_counter_ns()
            values,elapsed=base.burst(t,reference if name=="A" else probe,2,False)
            wall=(time.perf_counter_ns()-stamp)*1e-6
            peak=t.npu.max_memory_allocated()-allocated
            bad=runner.failed(t,dict(q=values[0]),d,("q",))
            del values
            check(accept(bad),"unstable direct terminal")
            sample[name]=dict(burst_ms=elapsed,wall_ms=wall,peak=peak,base=allocated,failed=[bad])
        info["samples"].append(dict(order=xy.sequence(i),values=sample))
    return info


def test_frame(t,dist,d,stream,norm):
    ctrl=xy.deployed()
    layout=xy.layout(ctrl,len(d["x"]))["A"]
    flows,pins,route=programs(layout)
    entries={a:replay.preload(t,dist,d,stream,norm,f,layout) for a,f in flows.items()}
    result=dict(layout=layout,variant_sha256=pins,runs=route,full={},trace={},samples=[])

    def sample(arm,retain):
        args,accept=entries[arm]
        flow=flows[arm]
        def call():
            return flow.compute(t,*args)
        dist.barrier()
        t.npu.synchronize()
        t.npu.reset_peak_memory_stats()
        start=t.npu.memory_allocated()
        stamp=time.perf_counter_ns()
        saved,ms=base.burst(t,call,2,retain)
        wall=(time.perf_counter_ns()-stamp)*1e-6
        peak=t.npu.max_memory_allocated()-start
        bad=[runner.failed(t,replay.logical(t,flow,args,obj),d,FIELDS) for obj in saved]
        return dict(burst_ms=ms,wall_ms=wall,base=start,peak=peak,failed=bad),accept(any(bad))

    for arm in ARMS:
        args,accept=entries[arm]
        bad=replay.trace(t,flows[arm],args,None,d)
        result["full"][arm]=bad
        if not accept(bad):
            return result
    for i in range(-1,N):
        record=result["trace"] if i<0 else {}
        order=list(ARMS) if i<0 else replay.sequence(i)
        if i>=0:
            result["samples"].append(dict(order=order,values=record))
        for arm in order:
            record[arm],ok=sample(arm,i<0)
            if not ok:
                return result
    args,accept=entries["A"]
    result["terminal"]=terminal(t,dist,d,args[3],route,accept)
    result["complete"]=True
    return result


def valid(value,count):
    base.valid(value,count)
    ms=value["wall_ms"]
    check(type(ms) in (float,int) and isfinite(ms) and ms>0,"invalid wall timing")


def terminal_stats(workers,route):
    per=[w["terminal"] for w in workers]
    width=per[0]["width"]
    passed=per[0]["all_exact"]
    check(type(passed) is bool and type(width) is int and width>0,"terminal types")
    for x in per:
        check(x["width"]==width and x["jobs"]==len(route["jobs"]) and
              x["all_exact"] is passed and x["reference"]==[],"terminal binding")
        if "unsupported" in x:
            check(not passed and type(x["unsupported"]) is str and x["unsupported"] and
                  "failed" not in x,"invalid rejection")
        else:
            count=x["mismatches"]
            check(type(count) is int and 0<=count<=route["rows"]*width and
                  x["failed"]==(["q"] if count else []),"terminal mismatch")
        check(len(x["samples"])==(N if passed else 0),"terminal timing gate")
    check(passed==all(x.get("failed")==[] for x in per),"global terminal result")
    summary=dict(all_exact=passed,logical_width=width,gemm_calls=len(route["jobs"]),
                 errors_per_rank=[x.get("unsupported") for x in per],
                 mismatches_per_rank=[x.get("mismatches") for x in per])
    if not passed:
        return summary
    for x in per:
        for i,sample in enumerate(x["samples"]):
            check(sample["order"]==xy.sequence(i) and set(sample["values"])==set(xy.ARMS),"terminal order")
            for z in sample["values"].values():
                valid(z,1)
    def worst(i,a,field):
        return max(x["samples"][i]["values"][a][field] for x in per)
    def clock(field):
        return xy.compare([[worst(i,a,field)/BURST for i in range(WARM,N)] for a in xy.ARMS])
    return dict(summary,control="three_linear_cat_inverse",candidate="affine_bmm_out",
                wall=clock("wall_ms"),device=clock("burst_ms"),
                peak_bytes={a:max(worst(i,a,"peak") for i in range(WARM,N)) for a in xy.ARMS})


def summarize(cfg,geom,workers):
    n=geom[2]
    layout=cfg["layouts"][str(n)]
    route=cfg["runs"][str(n)]
    check(len(workers)==4,"worker count")
    for w in workers:
        check((w["step"],w["layer"],w["rows"])==geom and w["layout"]==layout and
              w["variant_sha256"]==cfg["variant_sha256"] and w["runs"]==route and
              w.get("complete") is True and len(w["samples"])==N and
              w["full"]=={a:[] for a in ARMS},"frame binding or intermediate mismatch")
        for i,row in enumerate([dict(order=list(ARMS),values=w["trace"])]+w["samples"],-1):
            check(row["order"]==(list(ARMS) if i<0 else replay.sequence(i))
                  and set(row["values"])==set(ARMS),"chain order or coverage")
            for value in row["values"].values():
                valid(value,BURST if i<0 else 1)
    pairs={b+"_vs_"+a:replay.comparison(workers,a,b)
           for a,b in (("A","B"),("A","C"),("C","B"))}
    def worth(name):
        p=pairs[name]
        return p["promising"] and min(p[x]["paired_ms_saved"] for x in ("wall","device"))>=MIN_MS
    return dict(step=geom[0],layer=geom[1],rows=n,pairs=pairs,terminal=terminal_stats(workers,route),
                selective_read_holdout=worth("B_vs_A") and pairs["B_vs_C"]["promising"],
                selective_write_holdout=worth("C_vs_A"))


def audit(root,out,pin):
    cfg,_=plan(root)
    check(cfg["pin"]==pin,"plan changed")
    runner.tw_inputs.private(out)
    check((out.parent/"exit_code").read_text().strip()=="0","owner exit")
    paths=[out/f"rank-{i}.json" for i in range(4)]
    check(set(out.iterdir())==set(paths) and all(p.is_file() and not p.is_symlink() for p in paths),
          "output files")
    reports=[xy.read(p) for p in paths]
    for i,r in enumerate(reports):
        check((r["rank"],r["physical"])==(i,i+2) and r["config"]==cfg
              and len(r["frames"])==len(FRAMES),"rank or source mismatch")
    rows=[summarize(cfg,g,[r["frames"][i] for r in reports]) for i,g in enumerate(FRAMES)]
    count=len(rows)*4*len(ARMS)
    return dict(config=cfg,ranks_sha256=[sha(p) for p in paths],frames=rows,
                full_bf16_checks=count*len(replay.ALL_FIELDS),retained_bf16_checks=count*len(FIELDS)*BURST,
                timed_tail_bf16_checks=count*len(FIELDS)*N,
                exact_chain_checks=count*(len(replay.ALL_FIELDS)+len(FIELDS)*(BURST+N)),
                terminal_passed_frames=sum(r["terminal"]["all_exact"] for r in rows),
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
        FunctionType(runner.run.__code__,dict(vars(runner),plan=plan,test_frame=test_frame))(
            args.candidate,args.out,args.pin)
    else:
        check(bool(args.results)==bool(args.pin),"audit requires a frozen plan")
        obj=audit(args.candidate,args.results,args.pin) if args.results else plan(args.candidate)[0]
        print(json.dumps(obj,sort_keys=True,allow_nan=False))
