"""TokenWeave Fig 7b dependency intervention on the frozen three-piece ALT chain.

C/E = join25.C, D/F = AR1.2 issued after Down0 and before AR2.0. Only
E/F carry the extra device timeline. Same six collectives, GEMMs, cuts,
norm2 logical BA rows and residual ownership. No BA execution or serving.
Plan/run/audit as gatecost26.py. Only MAIN may invoke overlap26_owner.sh.
"""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median
import time
from types import ModuleType

import gatecost26 as g
from gatecost26 import (j,screen,xy,replay,runner,check,sha,identity,HERE,
                        BURST,FIELDS,FRAMES,N,WARM,instantiate)

ARMS=("C","D","E","F")
ORDER=("CDFE","DECF","EFDC","FCED")
OBS=("E","F")
STAGES=("ar1.0","ar1.1","ar1.2","ar2.0","ar2.1","ar2.2")
PAIRS=(("C","D"),("E","F"),("C","E"),("D","F"))
# Match the pinned join25.C source including whitespace before touching it.
MERGE='''            if key in ("q","norm2"):
                pieces = tuple(piece[name] for piece in pending)
                out[key] = scatter(t,pieces,route["logical"])
                if key != "q":
                    release_on_origin()
                del pieces
                for piece in pending:
                    del piece[name]
                continue
'''


def order(i):
    return list(ORDER[(i-WARM)%len(ORDER)])


def edit(src,old,new):
    check(src.count(old)==1,"source anchor")
    return src.replace(old,new)


def flows_for(layout):
    flows,pins,route=j.programs(layout)
    c=flows["C"]
    raw=Path(flows["A"].__file__).read_bytes()
    check(sha256(raw).hexdigest()==xy.LEAN,"parent")
    start='            if packed_out and key == "res2":'
    src=edit(raw.decode(),start,MERGE+start)
    check(sha256(src.encode()).hexdigest()==pins["C"],"join C source drift")
    # Keep both O2 storage references alive. Its normal ready event can only
    # be recorded after Down0. Waiting on an unrecorded event is unsafe.
    src=edit(src,'            enqueue(i, "1", a, r)',
              '''            if i == 2:
                deferred = (a, r)
            else:
                enqueue(i, "1", a, r)''')
    old='            enqueue(i, "2", a, h["residual"])'
    src=edit(src,old,'''            if i == 0:
                enqueue(2, "1", *deferred)
                del deferred
'''+old)
    d=ModuleType("overlap26_D")
    vars(d).update(route=route,scatter=screen.scatter)
    exec(compile(src,"<overlap26.D>","exec"),vars(d))
    check(d.reference is c.reference and d.RESTORE==c.RESTORE=="select","binding")
    return {"C":c,"D":d},dict(C=pins["C"],D=sha256(src.encode()).hexdigest())


def plan(root,rank=None):
    prev,frames=g.plan(root,rank)
    check(Path(g.__file__).resolve()==HERE/"gatecost26.py" and
          Path(__file__).resolve()==HERE/"overlap26.py","protocol import")
    pins=None
    for layout in prev["layouts"].values():
        _,actual=flows_for(layout)
        check(actual["C"]==prev["parent_core_sha256"] and actual["D"]!=actual["C"] and
              (pins is None or actual==pins) and layout["pieces"][0]==layout["pieces"][1],
              "sources or shapes")
        pins=actual
    cfg=dict(prev,stage="overlap26",gatecost_pin=prev["pin"],variants=pins,
             arms=list(ARMS),order=[order(i) for i in range(N)],collectives=list(STAGES),
             dependencies={"C":"O2->AR1.2","D":"Down0->AR1.2"},
             observed_arms=list(OBS),controls=["C","D"],instrumented={"E":"C","F":"D"})
    for key in ("pin","control_arm","observed_arm","targets_ms"):
        cfg.pop(key)
    cfg["sources"].update({f:sha(HERE/f) for f in ("overlap26.py","overlap26_owner.sh")})
    cfg["pin"]=identity(cfg)
    return cfg,frames


def bind(t,dist,d,stream,norm):
    layout=xy.layout(xy.deployed(),len(d["x"]))["A"]
    flows,pins=flows_for(layout)
    check(tuple(d["wup"].shape)==g.DIMS["gate_up"] and tuple(d["wd"].shape)==g.DIMS["down"]
          and d["wup"].dtype==d["wd"].dtype==t.bfloat16,"invalid FFN dimensions")
    entries={key:replay.preload(t,dist,d,stream,norm,flow,layout) for key,flow in flows.items()}
    return flows,pins,entries,layout


class Timeline:
    """Common main origin precedes all ARs via existing ready dependencies."""
    def __init__(self,t,d,pieces,stream,count):
        self.t,self.stream,self.d=t,stream,d
        self.ffn=g.Events(t,d,pieces,count)
        self.calls=count
        self.origin=[t.npu.Event(enable_timing=True) for _ in range(count)]
        self.reduce=[tuple(t.npu.Event(enable_timing=True) for _ in range(3)) for _ in range(6*count)]
        self.expected=[(m,key,True) for key in ("w1","w2") for m in pieces]*count
        self.started=self.invocations=0
        self.log=[]

    def wrap(self,fn):
        def compute(t,state,ar,norm,order,k,stream):
            self.origin[self.invocations].record()
            self.invocations+=1
            def collective(x):
                a,b,_=self.reduce[self.started]
                self.started+=1
                a.record()
                value=ar(x)
                b.record()
                return value
            def normalized(y,r,w):
                out=norm(y,r,w)
                self.reduce[len(self.log)][2].record()
                key="w1" if w is self.d["w1"] else "w2" if w is self.d["w2"] else None
                self.log.append((len(y),key,self.t.npu.current_stream()==self.stream and
                                 len(self.log)+1==self.started))
                return out
            return fn(self.ffn.wrap(t),state,collective,normalized,order,k,stream)
        return compute

    def finish(self):
        check(self.invocations==self.calls and self.started==6*self.calls and
              self.log==self.expected,"collective order or stream")
        ops=self.ffn.finish()
        result=[]
        for i,z in enumerate(self.origin):
            main=[[z.elapsed_time(a),z.elapsed_time(b)] for a,b in self.ffn.pairs[9*i:9*i+9]]
            comm=[[z.elapsed_time(v) for v in group] for group in self.reduce[6*i:6*i+6]]
            result.append(dict(main=main,comm=comm,ops=ops[i]))
        return result


def preflight(t,dist,d,stream,norm):
    flows,pins,entries,layout=bind(t,dist,d,stream,norm)
    rec=dict(phase="untimed_validation",layout=layout,variants=pins,full={},trace={},samples=[])
    for arm in ARMS:
        key=ARMS[ARMS.index(arm)%2]
        flow=flows[key]
        args,accept=entries[key]
        if arm in OBS:
            timeline=Timeline(t,d,layout["pieces"],stream,1)
            flow=replay.Proxy(flow,compute=timeline.wrap(flow.compute))
        bad=replay.trace(t,flow,args,None,d)
        rec["full"][arm]=bad
        if not accept(bad):
            return rec
        if arm in OBS:
            validate(timeline.finish()[0],arm)
    rec["complete"]=True
    return rec


def measure(t,dist,d,stream,norm):
    flows,pins,entries,layout=bind(t,dist,d,stream,norm)
    rec=dict(phase="paired",layout=layout,variants=pins,trace={},samples=[])
    for i in range(-1,N):
        retain=i<0
        sequence=list(ARMS) if retain else order(i)
        vals=rec["trace"] if retain else {}
        if not retain:
            rec["samples"].append(dict(order=sequence,values=vals))
        for arm in sequence:
            key=ARMS[ARMS.index(arm)%2]
            flow=flows[key]
            args,accept=entries[key]
            events=Timeline(t,d,layout["pieces"],stream,BURST) if arm in OBS else None
            impl=events.wrap(flow.compute) if events else flow.compute
            def call():
                return impl(t,*args)
            dist.barrier()
            t.npu.synchronize()
            t.npu.reset_peak_memory_stats()
            initial=t.npu.memory_allocated()
            start=time.perf_counter_ns()
            saved,elapsed=screen.base.burst(t,call,2,retain)
            wall=(time.perf_counter_ns()-start)*1e-6
            peak=t.npu.max_memory_allocated()-initial
            timeline=events.finish() if events else []
            bad=[runner.failed(t,replay.logical(t,flow,args,x),d,FIELDS) for x in saved]
            del saved
            vals[arm]=dict(base=initial,peak=peak,burst_ms=elapsed,wall_ms=wall,failed=bad,
                           timeline=timeline)
            if not accept(any(bad)):
                return rec
    rec["complete"]=True
    return rec


class Session(g.Session):
    def __init__(self,root,rank):
        self.cfg,self.frames=plan(root,rank)
        self.passed=0

    execute=instantiate(g.Session.execute,preflight=preflight,measure=measure)


run=instantiate(g.run,Session=Session)
compare=instantiate(replay.comparison,sequence=order)


def validate(r,arm):
    main,comm,ops=r["main"],r["comm"],r["ops"]
    check(arm in OBS and len(main)==len(ops)==9 and len(comm)==6 and
          all(len(x)==2 for x in main) and all(len(x)==3 for x in comm),"timeline coverage")
    for parts in (main,comm):
        ticks=[v for part in parts for v in part]
        check(all(type(x) in (float,int) and isfinite(x) and 0<=x<5e5 for x in ticks)
              and all(y>=x-0.002 for x,y in zip(ticks,ticks[1:])),"timeline order")
    check(all(g.positive(t) and abs((b-a)-t)<=0.002 for (a,b),t in zip(main,ops)),
          "MLP event timing")
    for i in range(3):
        check(comm[i][-1]<=main[3*i][0]+0.002 and comm[i+3][0]>=main[3*i+2][-1]-0.002,
              "AR1/AddNorm and AR2 ordering")
    if arm=="F":
        check(comm[2][0]>=main[2][-1]-0.002,"AR1.2 reached Down0 early")


def intersection(a,b):
    return max(0.,min(a[-1],b[-1])-max(a[0],b[0]))


def observed(workers,arm,pieces):
    values=[[w["samples"][i]["values"][arm]["timeline"][r] for w in workers]
            for i in range(WARM,N) for r in range(BURST)]
    info,hot=g.cost([[item["ops"] for item in group] for group in values])
    info.pop("sensitivity")
    info["pieces"]=[g.performance(m,[v[i*3:i*3+3] for v in hot]) for i,m in enumerate(pieces)]
    # Count intersections within one invocation on one rank. AR alone is
    # distinct from AR+AddNorm. Never sum overlap into projected time saved.
    flat=[z for repetition in values for z in repetition]
    overlaps={}
    for label,index in (("ar1.1",1),("ar1.2",2),("ar2.0",3)):
        for piece in (0,1):
            for op_index,op in enumerate(g.OPS):
                j0=piece*3+op_index
                intervals=[intersection(v["main"][j0],v["comm"][index][:2]) for v in flat]
                inclusive=[intersection(v["main"][j0],v["comm"][index]) for v in flat]
                overlaps[f"{label}_{op}.{piece}"]=dict(
                    median_ms=median(intervals),with_addnorm_ms=median(inclusive),
                    positive_count=sum(v>0.002 for v in intervals),
                    positive_with_addnorm_count=sum(v>0.002 for v in inclusive))
    info.update(event_overlap=overlaps,rank_repetitions=len(flat))
    return info,flat


def contrast(e,f):
    # Compare corresponding rank, measured pair, repetition AND operation.
    result={}
    for i,name in enumerate(g.OPS):
        def gap(r):
            return r["ops"][i]-r["ops"][i+3]
        def summary(es,fs):
            eg=median(map(gap,es))
            fg=median(map(gap,fs))
            saves=[median(x["ops"][i+3*p]-y["ops"][i+3*p] for x,y in zip(es,fs)) for p in (0,1)]
            return dict(original_gap_ms=eg,delayed_gap_ms=fg,piece0_saved_ms=saves[0],
                        piece1_saved_ms=saves[1],paired_gap_reduction_ms=median(
                            gap(x)-gap(y) for x,y in zip(es,fs)),
                        median_gap_nonpositive_after=bool(eg>0 and fg<=0),
                        piece0_improved=bool(saves[0]>0))
        result[name]=dict(summary(e,f),per_rank=[summary(e[r::4],f[r::4]) for r in range(4)])
    return result


def summarize(cfg,g0,workers):
    step,layer,n=g0
    layout=cfg["layouts"][str(n)]
    check(len(workers)==4,"rank coverage")
    for w in workers:
        check(w.get("complete") is True and w["phase"]=="paired" and
              (w["step"],w["layer"],w["rows"])==g0 and w["layout"]==layout and
              w["variants"]==cfg["variants"] and len(w["samples"])==N,
              "frame binding")
        for i,row in enumerate([dict(order=list(ARMS),values=w["trace"])]+w["samples"],-1):
            check(row["order"]==(list(ARMS) if i<0 else order(i)) and set(row["values"])==set(ARMS),
                  "paired order")
            for arm,x in row["values"].items():
                screen.valid(x,BURST if i<0 else 1)
                tl=x["timeline"]
                check(type(tl) is list and len(tl)==(BURST if arm in OBS else 0),"timeline count")
                for point in tl:
                    validate(point,arm)
                check(sum(sum(v["ops"]) for v in tl)<=x["burst_ms"]+0.01,"event accounting")
    pairs={b+"_vs_"+a:compare(workers,a,b) for a,b in PAIRS}
    obs={}
    e,f=None,None
    for a in OBS:
        info,raw=observed(workers,a,layout["pieces"])
        obs[a]=info
        if a=="E":
            e=raw
        else:
            f=raw
    return dict(step=step,layer=layer,rows=n,pairs=pairs,observed=obs,
                first_vs_second=contrast(e,f),
                uninstrumented_promising=pairs["D_vs_C"]["promising"])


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
                          variants=cfg["variants"])
            check(rec==expected,"missing or rejected numerical preflight")
    rows=[summarize(cfg,geom,[r["frames"][i+len(FRAMES)] for r in reports]) for i,geom in enumerate(FRAMES)]
    count=len(rows)*4*len(ARMS)
    full=count*len(replay.ALL_FIELDS)
    retained=count*len(FIELDS)*BURST
    tails=count*len(FIELDS)*N
    return dict(config=cfg,ranks_sha256=[sha(p) for p in paths],frames=rows,
                preflight_bf16_checks=full,retained_bf16_checks=retained,
                timed_tail_bf16_checks=tails,exact_chain_checks=full+retained+tails,
                measured_rank_repetitions_per_frame_arm=4*(N-WARM)*BURST,
                all_frames_uninstrumented_promising=all(row["uninstrumented_promising"] for row in rows),
                event_intervals_are_not_savings=True,hardware_utilization_measured=False,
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
