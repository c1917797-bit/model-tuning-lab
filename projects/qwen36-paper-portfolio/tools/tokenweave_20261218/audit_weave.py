"""Check all ranks, gates and event order. Timing is local to the projection chain."""
from pathlib import Path
import math
import sys
import json
from statistics import median

import tw_inputs
import tw_weave as w
from tw_capture import check,sha
from audit_tw import read

MODES=("native","serial","overlap")


def overlap(ev):
    def span(a):
        s,e=ev[a+".start"],ev[a+".end"]
        check(0<=s<e and math.isfinite(e),"bad event time")
        return s,e
    def common(a,b):
        x,y=span(a)
        p,q=span(b)
        return max(0,min(y,q)-max(x,p))
    for i in ("0","1"):
        stages=[span(x+"."+i) for x in ("o","ar1","mlp","ar2","q")]
        check(all(a[1]<=b[0]+0.02 for a,b in zip(stages,stages[1:])),"broken event dependency")
    return [common(a,b) for a,b in (("ar1.0","o.1"),("ar1.1","mlp.0"),("ar2.0","mlp.1"),("ar2.1","q.0"))]


def verdict(frame,workers):
    n=frame["rows"]
    check(len(workers)==4 and all((v["step"],v["rows"],v["layer"])==
          (frame["step"],n,frame["layer"]) for v in workers),"worker geometry")
    bad=[v["baseline"] for v in workers]
    entry=dict(step=frame["step"],layer=frame["layer"],rows=n,baseline=bad,trials=[])
    if any(bad):
        check(all(not v["trials"] for v in workers),"timed failed control")
        return entry
    for v in workers:
        check([q["cut"] for q in v["trials"]]==w.cuts(n),"incomplete sweep")
    for group in zip(*(v["trials"] for v in workers)):
        k=group[0]["cut"]
        failures={p:[g[p] for g in group] for p in ("serial","failed")}
        row=dict(cut=k)
        entry["trials"].append(row)
        if any(any(x) for x in failures.values()):
            check(all(not g["samples"] for g in group),"timed failed split")
            row["failed_fields"]=failures
            continue
        check(all(len(g["samples"])==10 for g in group),"missing trials")
        edges=[overlap(g["events"]) for g in group]
        row["overlap_ms_by_edge"]=[median(col) for col in zip(*edges)]
        trials={p:[] for p in MODES}
        valid=True
        for i,col in enumerate(zip(*(g["samples"] for g in group))):
            check(all(set(v)==set(MODES) for v in col),"mode")
            for p in MODES:
                check(all(math.isfinite(v[p][0]) and v[p][0]>0 for v in col),"time")
                valid &= all(v[p][1] is True for v in col)
                if i>=2:
                    trials[p].append(max(v[p][0] for v in col))
        row["timed_outputs_equal"]=valid
        if valid:
            row["ms"]={p:median(t) for p,t in trials.items()}
            row["native_minus_pipeline_ms"]=median(a-b for a,b in zip(trials["native"],trials["overlap"]))
            row["wins"]=sum(a>b for a,b in zip(trials["native"],trials["overlap"]))
            row["order_delta_ms"]=[median(a-b for a,b in zip(trials["native"][o::2],trials["overlap"][o::2])) for o in (0,1)]
    return entry


def audit(root,out):
    base=Path(__file__).resolve().parent
    plan=tw_inputs.plan(root)
    check(read(out.parent/"exit_code")==0,"not cleanly closed")
    reports=[read(out/f"rank-{i}.json") for i in range(4)]
    for i,r in enumerate(reports):
        check((r["rank"],r["physical"])==(i,i+2) and r["plan_sha"]==plan["plan_sha"] and
              len(r["frames"])==len(plan["frames"]) and r["driver"]==sha(base/"tw_pipeline.py")
              and r["inputs"]==sha(tw_inputs.__file__) and r["core"]==sha(w.__file__),"identity")
    return dict(plan_sha=plan["plan_sha"],diagnostic_only=True,
                frames=[verdict(f,[r["frames"][i] for r in reports]) for i,f in enumerate(plan["frames"])])


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1]),Path(sys.argv[2])),allow_nan=False,sort_keys=True))
