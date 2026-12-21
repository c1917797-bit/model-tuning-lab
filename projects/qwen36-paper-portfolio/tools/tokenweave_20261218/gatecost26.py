"""AdaptCore feasibility only. TP4, four sealed Q32 mixed frames, join25.C.

C has no inner timing events. E observes the same C via main-stream event
pairs around each of three native GateUp/SwiGLU/Down triplets. No replacement
GEMM, data movement, new reduction, BA or serving. Use gatecost26_owner.sh
under MAIN. Plan/audit CLI matches join25.py.
"""
import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
from statistics import median
import time
from types import SimpleNamespace as NS

import join25 as j
from join25 import (screen, xy, replay, runner, check, sha, identity, HERE,
                    BURST, FIELDS, FRAMES, N, instantiate)

ARMS=("C","E")
OPS=("gate_up","swiglu","down")
WARM=screen.WARM
# Linear weight [N,K]. Do not assign nominal FLOPs to the nonlinear activation.
DIMS={"gate_up":(8704,5120),"down":(5120,4352)}
TARGETS={"Q32":4.10,"Q64_scenario_only":3.32}


def order(i):
    return list(ARMS if i%2==0 else ARMS[::-1])


def plan(root,rank=None):
    prev,frames=j.plan(root,rank)
    check(Path(j.__file__).resolve()==HERE/"join25.py" and
          Path(__file__).resolve()==HERE/"gatecost26.py" and
          (BURST,WARM,N)==(6,2,14) and len(replay.ALL_FIELDS)==11,"protocol drift")
    cfg=dict(stage="gatecost26",source_join_pin=prev["pin"],
             sources=dict(prev["sources"]),plan_sha=prev.get("plan_sha"),
             parent_core_sha256=prev["variant_sha256"]["C"],
             layouts=prev["layouts"],arms=list(ARMS),order=[order(i) for i in range(N)],
             operators=list(OPS),kn={key:[k,n] for key,(n,k) in DIMS.items()},
             full_fields=list(replay.ALL_FIELDS),fields=list(FIELDS),
             targets_ms=TARGETS,burst=BURST,depth=2,warm=WARM,pairs=N-WARM,
             projection_chain_only=True,ba_logical=True,ba_executed=False,
             all_frames_preflight=True,source_length=32768,model_claim=False,
             observed_arm="E",control_arm="C",online_policy_changed=False)
    cfg["sources"].update({f:sha(HERE/f) for f in ("gatecost26.py","gatecost26_owner.sh")})
    cfg["pin"]=identity(cfg)
    return cfg,frames


def bind(t,dist,d,stream,norm):
    layout=xy.layout(xy.deployed(),len(d["x"]))["A"]
    flows,pins,_=j.programs(layout)
    flow=flows["C"]
    check(tuple(d["wup"].shape)==DIMS["gate_up"] and tuple(d["wd"].shape)==DIMS["down"]
          and d["wup"].dtype==d["wd"].dtype==t.bfloat16 and
          DIMS["gate_up"][0]==2*DIMS["down"][1],"invalid FFN dimensions")
    args,accept=replay.preload(t,dist,d,stream,norm,flow,layout)
    return flow,args,accept,layout,pins["C"]


class Events:
    """Preallocate event objects outside the measured interval, no inner sync."""
    def __init__(self,t,d,pieces,calls):
        self.main=t.npu.current_stream()
        self.d=d
        self.schedule=[(m,key) for m in pieces for key in OPS]*calls
        self.pairs=[(t.npu.Event(enable_timing=True),t.npu.Event(enable_timing=True))
                    for _ in self.schedule]
        self.log=[]

    def wrap(self,t):
        raw=t.nn.functional.linear
        act=t.ops.npu.npu_swiglu
        def call(name,fn,x,*args):
            a,b=self.pairs[len(self.log)]
            self.log.append((len(x),name,t.npu.current_stream()==self.main))
            a.record()
            y=fn(x,*args)
            b.record()
            return y
        def linear(x,w):
            if w is self.d["wup"]:
                return call("gate_up",raw,x,w)
            if w is self.d["wd"]:
                return call("down",raw,x,w)
            return raw(x,w)
        def activation(x):
            return call("swiglu",act,x)
        return replay.Proxy(t,nn=NS(functional=NS(linear=linear)),
                            ops=NS(npu=NS(npu_swiglu=activation)))

    def finish(self):
        check(self.log==[(m,key,True) for m,key in self.schedule],"main FFN stream or order")
        values=[a.elapsed_time(b) for a,b in self.pairs]
        check(all(positive(x) for x in values),"invalid inner time")
        return [values[i:i+9] for i in range(0,len(values),9)]


def positive(x):
    return type(x) in (float,int) and isfinite(x) and 0<x<5e5


def preflight(t,dist,d,stream,norm):
    flow,args,accept,layout,pin=bind(t,dist,d,stream,norm)
    rec=dict(phase="untimed_validation",layout=layout,core=pin,full={},trace={},samples=[])
    for arm in ARMS:
        observed=flow
        if arm=="E":
            events=Events(t,d,layout["pieces"],1)
            def capture(proxy,*inner):
                return flow.compute(events.wrap(proxy),*inner)
            observed=replay.Proxy(flow,compute=capture)
        bad=replay.trace(t,observed,args,None,d)
        rec["full"][arm]=bad
        if not accept(bad):
            return rec
        if arm=="E":
            # Validate the exact instrumented code but never report this
            # clone-heavy trace as a timing observation.
            events.finish()
    rec["complete"]=True
    return rec


def measure(t,dist,d,stream,norm):
    flow,args,accept,layout,pin=bind(t,dist,d,stream,norm)
    rec=dict(phase="paired",layout=layout,core=pin,trace={},samples=[])
    for i in range(-1,N):
        retain=i<0
        sequence=list(ARMS) if retain else order(i)
        vals=rec["trace"] if retain else {}
        if not retain:
            rec["samples"].append(dict(order=sequence,values=vals))
        for arm in sequence:
            events=Events(t,d,layout["pieces"],BURST) if arm=="E" else None
            impl=events.wrap(t) if events else t
            def call():
                return flow.compute(impl,*args)
            dist.barrier()
            t.npu.synchronize()
            t.npu.reset_peak_memory_stats()
            initial=t.npu.memory_allocated()
            start=time.perf_counter_ns()
            saved,elapsed=screen.base.burst(t,call,2,retain)
            wall=(time.perf_counter_ns()-start)*1e-6
            peak=t.npu.max_memory_allocated()-initial
            times=events.finish() if events else []
            bad=[runner.failed(t,replay.logical(t,flow,args,x),d,FIELDS) for x in saved]
            del saved
            vals[arm]=dict(base=initial,peak=peak,burst_ms=elapsed,wall_ms=wall,failed=bad,
                           piece_ops_ms=times)
            if not accept(any(bad)):
                return rec
    rec["complete"]=True
    return rec


class Session:
    def __init__(self,root,rank):
        self.cfg,self.frames=plan(root,rank)
        self.passed=0

    def __getitem__(self,index):
        return self.frames[index]

    def __iter__(self):
        # The runner reads capture metadata first, without starting devices.
        yield from self.frames
        if self.passed==len(FRAMES):
            yield from self.frames

    def execute(self,t,dist,d,stream,norm):
        if self.passed<len(FRAMES):
            check(len(d["x"])==FRAMES[self.passed][2],"preflight order")
            rec=preflight(t,dist,d,stream,norm)
            if rec.get("complete"):
                self.passed+=1
            return rec
        return measure(t,dist,d,stream,norm)


def run(root,out,pin):
    session=None
    def configure(root,rank):
        nonlocal session
        session=Session(root,rank)
        return session.cfg,session
    def step(*args):
        return session.execute(*args)
    instantiate(runner.run,plan=configure,test_frame=step)(root,out,pin)


def required(service):
    """Fixed-work sensitivity only. No credit for hidden, overlapped work."""
    check(positive(service),"invalid service")
    def need(target):
        return dict(target_ms=target,remaining_ms=service-target,
                    possible_by_time_alone=service>target,
                    required_speedup=service/(service-target) if service>target else None)
    return {name:dict(full=need(delta),fifth=need(delta/5)) for name,delta in TARGETS.items()}


def ops(numbers):
    return {key:sum(numbers[i::3]) for i,key in enumerate(OPS)}


def matmul_flops(m,key):
    n,k=DIMS[key]
    return 2*m*n*k


def performance(m,rows):
    """TFLOP/s for one rank, normalized by event service, not accelerator peak."""
    times={key:median(v[i] for v in rows) for i,key in enumerate(OPS)}
    return dict(rows=m,observations=len(rows),median_ms=times,
                effective_tflops={k:matmul_flops(m,k)/times[k]/1e9 for k in DIMS})


def cost(values):
    """For every repetition take ONE rank after summing all nine intervals.

    values[round*BURST + repetition][rank] is a single sequence of nine
    times. No sum of rank maxima, per-piece medians or concurrent operations.
    """
    names=("gate_up","swiglu","down","gemms","mlp")
    totals={key:[] for key in names}
    hot=[]
    selected=[]
    for group in values:
        check(len(group)==4 and all(len(row)==9 and all(positive(v) for v in row)
                                     for row in group),"event coverage")
        scores=[ops(row) for row in group]
        for x in scores:
            x.update(gemms=x["gate_up"]+x["down"],mlp=sum(x[key] for key in OPS))
        for key in names:
            totals[key].append(max(x[key] for x in scores))
        rank=max(range(4),key=lambda r:scores[r]["mlp"])
        selected.append(rank)
        hot.append(group[rank])
    medians={k:median(seq) for k,seq in totals.items()}
    return dict(slowest_rank_ms=medians,slowest_mlp_rank_counts=dict(Counter(selected)),
                repetitions=len(values),sensitivity={k:required(medians[k]) for k in ("gate_up","gemms","mlp")}),hot


def instrumentation(workers):
    def worst(i,a,field):
        return max(w["samples"][i]["values"][a][field] for w in workers)
    def clock(field):
        raw={a:[worst(i,a,field)/BURST for i in range(WARM,N)] for a in ARMS}
        extra=[e-c for e,c in zip(raw["E"],raw["C"])]
        return dict(median_ms={a:median(v) for a,v in raw.items()},
                    paired_overhead_ms=median(extra),paired_overhead_list_ms=extra,
                    paired_overhead_pct=median(100*d/c for d,c in zip(extra,raw["C"])),
                    by_order_ms={key:median(extra[i::2]) for i,key in enumerate(("CE","EC"))})
    return dict(wall=clock("wall_ms"),device=clock("burst_ms"),
                regular_peak_bytes={a:max(worst(i,a,"peak") for i in range(WARM,N)) for a in ARMS},
                retained_peak_bytes={a:max(w["trace"][a]["peak"] for w in workers) for a in ARMS})


def summarize(cfg,g,workers):
    step,layer,n=g
    layout=cfg["layouts"][str(n)]
    check(len(workers)==4,"rank coverage")
    for w in workers:
        check(w.get("complete") is True and w["phase"]=="paired" and
              (w["step"],w["layer"],w["rows"])==g and w["layout"]==layout and
              w["core"]==cfg["parent_core_sha256"] and len(w["samples"])==N,
              "frame binding")
        for i,row in enumerate([dict(order=list(ARMS),values=w["trace"])]+w["samples"],-1):
            check(row["order"]==(list(ARMS) if i<0 else order(i)) and set(row["values"])==set(ARMS),
                  "paired order")
            for arm,x in row["values"].items():
                screen.valid(x,BURST if i<0 else 1)
                times=x["piece_ops_ms"]
                check(type(times) is list and len(times)==(BURST if arm=="E" else 0) and
                      all(len(v)==9 and all(positive(t) for t in v) for v in times),"event coverage")
                # All FFN events are nested, non-overlapping intervals on main.
                check(sum(map(sum,times))<=x["burst_ms"]+0.01,"event accounting")
    values=[[w["samples"][i]["values"]["E"]["piece_ops_ms"][rep] for w in workers]
            for i in range(WARM,N) for rep in range(BURST)]
    info,hot=cost(values)
    info.update(step=step,layer=layer,rows=n,instrumentation=instrumentation(workers),
                effective_tflops={k:matmul_flops(n,k)/info["slowest_rank_ms"][k]/1e9 for k in DIMS},
                pieces=[performance(m,[v[i*3:i*3+3] for v in hot])
                        for i,m in enumerate(layout["pieces"])])
    return info


def audit(root,out,pin):
    cfg,_=plan(root)
    check(cfg["pin"]==pin,"plan changed")
    runner.tw_inputs.private(out)
    check((out.parent/"exit_code").read_text().strip()=="0","owner exit")
    paths=[out/f"rank-{i}.json" for i in range(4)]
    check(set(out.iterdir())==set(paths) and all(p.is_file() and not p.is_symlink() for p in paths),
          "output files")
    reports=[xy.read(p) for p in paths]
    for rank,r in enumerate(reports):
        check((r["rank"],r["physical"])==(rank,rank+2) and r["config"]==cfg and
              len(r["frames"])==2*len(FRAMES),"rank or source mismatch")
        for (step,layer,n),rec in zip(FRAMES,r["frames"]):
            expected=dict(step=step,layer=layer,rows=n,phase="untimed_validation",trace={},samples=[],
                          complete=True,full={a:[] for a in ARMS},layout=cfg["layouts"][str(n)],
                          core=cfg["parent_core_sha256"])
            check(rec==expected,"missing or rejected numerical preflight")
    rows=[summarize(cfg,g,[r["frames"][i+len(FRAMES)] for r in reports]) for i,g in enumerate(FRAMES)]
    count=len(rows)*4*len(ARMS)
    full=count*len(replay.ALL_FIELDS)
    retained=count*len(FIELDS)*BURST
    tails=count*len(FIELDS)*N
    return dict(config=cfg,ranks_sha256=[sha(p) for p in paths],frames=rows,
                preflight_bf16_checks=full,retained_bf16_checks=retained,
                timed_tail_bf16_checks=tails,exact_chain_checks=full+retained+tails,
                measured_inner_pairs=len(rows)*4*(N-WARM)*BURST*9,
                event_intervals_are_not_savings=True,communication_overlap_not_measured=True,
                q64_measured=False,formal=False,model_claim=False,online_policy_changed=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate",type=Path)
    p.add_argument("results",type=Path,nargs="?")
    p.add_argument("--out",type=Path)
    p.add_argument("--pin")
    args=p.parse_args()
    if args.out:
        check(args.pin and not args.results,"run requires a frozen plan")
        run(args.candidate,args.out,args.pin)
    else:
        check(bool(args.results)==bool(args.pin),"audit requires a frozen plan")
        obj=audit(args.candidate,args.results,args.pin) if args.results else plan(args.candidate)[0]
        print(json.dumps(obj,sort_keys=True,allow_nan=False))
