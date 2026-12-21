"""GateUp/communication contention on the sealed TokenWeave/ALT projection.

C/E reuse join25.C (XY-Serve-inspired placement). D/F add one wait for
AR1.2 + AddNorm1.2 on main before GateUp0. Only E/F instrument the existing
streams. The extra wait, storage lifetimes and all six collectives are
inside the comparison. No BA execution, new kernel or serving changes.
Only MAIN runs share28_owner.sh. The CLI mirrors overlap26.py.
"""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median
from types import ModuleType

import overlap26 as o
from overlap26 import (g, j, xy, screen, replay, check, sha, identity, HERE,
                       instantiate, BURST, FRAMES, edit, intersection)

FROZEN = {"overlap26.py":"c6a6f3958beebc8cfc0fcf9890c13c169c40a65230d6f0c3ba730de085e0466f",
          "overlap26_owner.sh":"cc4ca479a96a9b1e39d2c77f5be26c497855f7ae1cd0fdad57b5dd63fd4639ba",
          "gatecost26.py":"9ecc93c75543dcb720f690d924eea5d82e9d8a2e44e786ee0466513543cf3bc5"}
TOL = 0.002  # Existing overlap26 cross-stream timestamp tolerance in ms.


def flows_for(layout):
    flows,pins,route=j.programs(layout)
    raw=Path(flows["A"].__file__).read_bytes()
    check(sha256(raw).hexdigest()==xy.LEAN,"parent")
    anchor='            if packed_out and key == "res2":'
    src=edit(raw.decode(),anchor,o.MERGE+anchor)
    check(sha256(src.encode()).hexdigest()==pins["C"],"control source")
    # All three AR1 calls and each piece's done event are already submitted.
    # Do not pop the third event or free its producer before acquire(2).
    target='            mark(f"mlp.{i}.start")'
    check(src.index('enqueue(i, "1", a, r)') < src.index(target) <
          src.index('up = linear(h["value"], d["wup"])'),"queue order")
    src=edit(src,target,'''            if i == 0 and stream is not None:
                main.wait_event(pending[2]["done"])
'''+target)
    delayed=ModuleType("share28_D")
    vars(delayed).update(route=route,scatter=screen.scatter)
    exec(compile(src,"<share28.D>","exec"),vars(delayed))
    control=flows["C"]
    check(delayed.reference is control.reference and
          delayed.RESTORE==control.RESTORE=="select","binding")
    return {"C":control,"D":delayed},dict(C=pins["C"],D=sha256(src.encode()).hexdigest())


def plan(root,rank=None):
    check(Path(o.__file__).resolve()==HERE/"overlap26.py" and
          Path(__file__).resolve()==HERE/"share28.py","protocol import")
    for f,h in FROZEN.items():
        check(sha(HERE/f)==h,"protocol drift "+f)
    prev,frames=g.plan(root,rank)
    pins=None
    for layout in prev["layouts"].values():
        _,actual=flows_for(layout)
        check(actual["C"]==prev["parent_core_sha256"] and actual["D"]!=actual["C"] and
              (pins is None or actual==pins) and layout["pieces"][0]==layout["pieces"][1],
              "sources or shapes")
        pins=actual
    cfg=dict(prev,stage="share28",gatecost_pin=prev["pin"],variants=pins,
             arms=list(o.ARMS),order=[o.order(i) for i in range(o.N)],collectives=list(o.STAGES),
             gate0_ready_after={"C":0,"D":2},waits_per_call={"E":6,"F":7},
             observed_arms=list(o.OBS),controls=["C","D"],instrumented={"E":"C","F":"D"},
             threshold_both_clocks_ms=screen.MIN_MS,no_regular_peak_growth=True)
    for key in ("pin","control_arm","observed_arm","targets_ms"):
        cfg.pop(key)
    cfg["sources"].update({f:sha(HERE/f) for f in (*FROZEN,"share28.py","share28_owner.sh")})
    cfg["pin"]=identity(cfg)
    return cfg,frames


class Timeline(o.Timeline):
    """Wrap main waits only. FFN, collectives and normalization keep the actual streams."""
    def __init__(self,t,d,pieces,stream,count):
        super().__init__(t,d,pieces,stream,count)
        self.waits=[[(t.npu.Event(enable_timing=True),t.npu.Event(enable_timing=True))
                     for _ in range(7)] for _ in range(count)]
        self.counts=[]

    def wrap(self,fn):
        def watch(t,*args):
            npu=t.npu
            main=npu.current_stream()
            markers=self.waits[len(self.counts)]
            seen=[]
            def wait(event):
                check(npu.current_stream()==main and len(seen)<7,"wait stream")
                a,b=markers[len(seen)]
                seen.append(event)
                a.record()
                main.wait_event(event)
                b.record()
            proxy=replay.Proxy(main,wait_event=wait)
            def current():
                active=npu.current_stream()
                return proxy if active==main else active
            out=fn(replay.Proxy(t,npu=replay.Proxy(npu,current_stream=current)),*args)
            # Original waits consume six unique completion events. D/F additionally
            # read the very same event for piece 2 early, without consuming it.
            check(len(seen) in (6,7) and len({id(e) for e in seen})==6 and
                  (len(seen)==6 or seen[1] is seen[3]),"AR1.2 wait provenance")
            self.counts.append(len(seen))
            return out
        return super().wrap(watch)

    def finish(self):
        rows=super().finish()
        check(len(self.counts)==len(rows),"wait records")
        for i,row in enumerate(rows):
            z=self.origin[i]
            row["waits"]=[[z.elapsed_time(a),z.elapsed_time(b)]
                          for a,b in self.waits[i][:self.counts[i]]]
        return rows


def validate(row,arm):
    check(arm in o.OBS,"instrumented arm")
    # The original F used a different intervention. Both new arms keep the
    # original collective order, so apply its E checks to both.
    o.validate(row,"E")
    waits=row["waits"]
    late=arm=="F"
    check(len(waits)==6+late and all(len(w)==2 for w in waits),"wait count")
    main=row["main"]
    events=[v for part in (waits[:1+late],main[:3],waits[1+late:2+late],
            main[3:6],waits[2+late:3+late],main[6:],waits[3+late:]) for pair in part for v in pair]
    check(all(type(x) in (float,int) and isfinite(x) and 0<=x<5e5 for x in events)
          and all(y>=x-TOL for x,y in zip(events,events[1:])),"wait order")
    pieces=[0,2,1,2,3,4,5] if late else list(range(6))
    check(all(row["comm"][p][2]<=w[1]+TOL for p,w in zip(pieces,waits)),
          "wait before completion")
    if late:
        check(row["comm"][2][2]<=main[0][0]+TOL,"GateUp0 early")


bind=instantiate(o.bind,flows_for=flows_for)
preflight=instantiate(o.preflight,bind=bind,Timeline=Timeline,validate=validate)
measure=instantiate(o.measure,bind=bind,Timeline=Timeline)


class Session(g.Session):
    def __init__(self,root,rank):
        self.cfg,self.frames=plan(root,rank)
        self.passed=0

    execute=instantiate(g.Session.execute,preflight=preflight,measure=measure)


run=instantiate(g.run,Session=Session)


def durations(row):
    """One rank and call. Wait intervals include the cost of the markers."""
    waits=[max(0.,b-a) for a,b in row["waits"]]
    result={"before_gate0":sum(waits[:-5]),"before_gate1":waits[-5],
            "before_gate2":waits[-4],"before_q":sum(waits[-3:]),
            "main_wait":sum(waits),"extra_wait":waits[1] if len(waits)==7 else 0.}
    for i,name in enumerate(o.STAGES):
        a,b,c=row["comm"][i]
        result[name]=max(0.,b-a)
        result[name+"_norm"]=max(0.,c-b)
    for piece in range(3):
        for i,key in enumerate(g.OPS):
            result[f"{key}.{piece}"]=row["ops"][3*piece+i]
        gate=row["main"][3*piece]
        result[f"gate_ar.{piece}"]=sum(intersection(gate,v[:2]) for v in row["comm"])
        result[f"gate_ar_norm.{piece}"]=sum(intersection(gate,v) for v in row["comm"])
    return result


def paired(left,right):
    check(len(left)==len(right)>0,"unpaired")
    es,fs=map(lambda rows:[durations(row) for row in rows],(left,right))
    def summarize(e,f):
        return {key:dict(E=median(v[key] for v in e),F=median(v[key] for v in f),
                         paired_saved=median(a[key]-b[key] for a,b in zip(e,f)))
                for key in es[0]}
    return dict(pooled=summarize(es,fs),
                per_rank=[summarize(es[r::4],fs[r::4]) for r in range(4)])


def summarize(cfg,geom,workers):
    # Parent reader enforces every one of the four ranks, order, 11-value
    # preflight, retained and timed tails, inner event coverage and both clocks.
    flat={}
    def observed(workers,arm,pieces):
        info,raw=o.observed(workers,arm,pieces)
        flat[arm]=raw
        return info,raw
    result=instantiate(o.summarize,validate=validate,observed=observed)(cfg,geom,workers)
    result["paired_events_ms"]=paired(flat["E"],flat["F"])
    result["uninstrumented_promising"]=j.worth(result["pairs"]["D_vs_C"])
    return result


def audit(root,out,pin):
    report=instantiate(o.audit,plan=plan,summarize=summarize)(root,out,pin)
    report["measured_wait_intervals"]=len(FRAMES)*4*(o.N-o.WARM)*BURST*(6+7)
    report["eligible_for_holdout"]=report["all_frames_uninstrumented_promising"]
    report["causal_scope"]="Single dependency intervention including the wait and following normalization"
    return report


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
