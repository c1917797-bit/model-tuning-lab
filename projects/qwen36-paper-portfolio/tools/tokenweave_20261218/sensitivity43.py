"""Paired resource sensitivity for the TP4 S43 counterfactual, never model credit.

Run after a fresh owner audit. Preserve all six collective dependencies, the
measured E gaps and the E burst residual. Durations borrowed from F include
rank rendezvous, cache effects and launch jitter. They are an intervention,
not a new optimization. Never subtract overlap areas from elapsed time.
"""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median

ORDERS=("CDFE","DECF","EFDC","FCED")
N=6
EPS=.002
SOURCES=("all","compute","collectives","optimistic","gate","down","o","q")
TARGETS={str(k):1000*16384*(1/146.2354-1/(132.2829*(1+k/100)))/(68*63)
         for k in (15,30)}


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def nodes(row):
    # Main follows three O, three complete MLPs and three Q(KV/Z) calls.
    # AR1 + Norm1 follows O. AR2 + Norm2 follows Down. No early consumption.
    groups=(("o",3,2),("main",9,2),("q",3,2),("comm",6,3))
    for key,count,width in groups:
        need(len(row[key])==count, "missing event "+key)
        for t in row[key]:
            need(len(t)==width and all(type(x) in (float,int) and isfinite(x) and 0<=x<5000 for x in t)
                 and all(a<=b+EPS for a,b in zip(t,t[1:])) and t[0]<t[-1],"invalid clock")
    out={}
    def add(key,t,parents):
        start,end=t[0],t[-1]
        deps=[p for p in parents if p]
        ready=max((out[p][1] for p in deps),default=0.)
        need(start+EPS>=ready, "violation of "+str(key))
        out[key]=(start,end,deps)
    main=side=None
    for i,interval in enumerate(row["o"]):
        add(("o",i),interval,[main])
        main=("o",i)
        add(("ar",i),row["comm"][i],[main,side])
        side=("ar",i)
    for i in range(3):
        for j,key in enumerate(("gate","act","down")):
            add((key,i),row["main"][3*i+j],[main,("ar",i) if j==0 else None])
            main=(key,i)
        add(("ar",3+i),row["comm"][3+i],[main,side])
        side=("ar",3+i)
    for i,interval in enumerate(row["q"]):
        add(("q",i),interval,[main,("ar",3+i)])
        main=("q",i)
    done=row["done"]
    need(type(done) in (int,float) and out[main][1]<=done+EPS and done<5000, "missing tail")
    return out


def evaluate(e,f):
    """Propagate only changes in readiness, so replacing E by E is exact."""
    a,b=nodes(e),nodes(f)
    for i in range(6):
        successor=(("o",1),("o",2),("gate",0),("gate",1),("gate",2),("q",0))[i]
        need(b[("ar",i)][1]<=b[successor][0]+EPS,"F is not serialized")
    def saved(mode):
        shift={}
        for key,(start,end,parents) in a.items():
            prior=max((a[p][1] for p in parents),default=0.)
            now=max((a[p][1]+shift[p] for p in parents),default=0.)
            delta=b[key][1]-b[key][0]-(end-start)
            if mode=="optimistic":
                delta=min(0.,delta)
            elif mode not in ("all",key[0],"collectives" if key[0]=="ar" else "compute"):
                delta=0.
            shift[key]=now-prior+delta
            need(start+now-prior>=-EPS*len(a),"negative projected start")
        return -shift[("q",2)]
    out={m:saved(m) for m in SOURCES}
    need(out["optimistic"]>=max(0.,out["all"])-1e-8,"sensitivity monotonicity")
    return out


def one_sample(rows):
    need(len(rows)==4 and all(set(t)==set("CDEF") for t in rows),"rank/arm coverage")
    for t in rows:
        for name,value in t.items():
            need(all(type(v) in (int,float) and 0<v<10000 and isfinite(v)
                     for v in (value["burst_ms"],value["wall_ms"])),"bad burst")
            need(len(value["timeline"])==(N if name in "EF" else 0),"timeline count")
            if name in "EF":
                need(sum(z["done"] for z in value["timeline"])<=value["burst_ms"]+N*EPS,
                     "event windows exceed burst")
    translations=[]
    for t in rows:
        translations.append([evaluate(x,y) for x,y in zip(t["E"]["timeline"],t["F"]["timeline"])])
    def peak(a,clk="burst_ms"):
        return max(t[a][clk] for t in rows)/N
    estimates={}
    for mode in SOURCES:
        changed=[t["E"]["burst_ms"]-sum(x[mode] for x in steps) for t,steps in zip(rows,translations)]
        need(min(changed)>0,"nonphysical result")
        estimates[mode]=peak("E")-max(changed)/N
    return dict(control_ms=peak("C"),serial_ms=peak("D"),
                serial_extra_device=peak("D")-peak("C"),
                serial_extra_wall=peak("D","wall_ms")-peak("C","wall_ms"),
                marker_overhead_parallel=peak("E")-peak("C"),
                marker_overhead_serial=peak("F")-peak("D"),**estimates)


def frame(records):
    need(len(records)==4 and all(len(r["samples"])==14 and r["complete"] is True and
         r["rows"]==records[0]["rows"] for r in records),"frame coverage")
    values=[]
    for i in range(2,14):
        parts=[r["samples"][i] for r in records]
        need(all("".join(p["order"])==ORDERS[(i-2)%4] for p in parts),"order change")
        values.append(one_sample([p["values"] for p in parts]))
    medians={k:median([x[k] for x in values]) for k in values[0]}
    order_stats={order:median(x["all"] for x in values[i::4]) for i,order in enumerate(ORDERS)}
    positive=sum(x["all"]>0 for x in values)
    return dict(rows=records[0]["rows"],ms_per_call=medians,paired_ms=values,
                all_by_order=order_stats,positive_all=positive,
                stable_positive=positive>=7 and min(order_stats.values())>0,
                optimistic_reaches_15=medians["optimistic"]>=TARGETS["15"],
                optimistic_reaches_30=medians["optimistic"]>=TARGETS["30"])


def read(path,pin):
    need(path.is_file() and not path.is_symlink(),"evidence file")
    raw=path.read_bytes()
    need(sha256(raw).hexdigest()==pin,"digest drift "+path.name)
    return json.loads(raw)


def run(owner,report,pin):
    need(owner.is_dir() and not owner.is_symlink() and (owner/"exit_code").read_text().strip()=="0",
         "bad owner")
    doc=read(report,pin)
    pins=doc["ranks_sha256"]
    need(len(pins)==len(set(pins))==4 and doc["exact_chain_checks"]==4544,
         "failed numerical coverage")
    frames=[]
    for rank,sha in enumerate(pins):
        record=read(owner/"results"/f"rank-{rank}.json",sha)
        need(record["rank"]==rank and record["physical"]==rank+2 and record["config"]==doc["config"]
             and len(record["frames"])==8,"wrong rank or plan")
        frames.append(record["frames"][4:])
    result=[frame(group) for group in zip(*frames)]
    need([z["rows"] for z in result]==[7184,7200,7722,7218],"unexpected source frames")
    return dict(owner=owner.name,audit_sha256=pin,source=sha256(Path(__file__).read_bytes()).hexdigest(),
                frames=result,Q32_target_ms_per_call=TARGETS,
                projected_only=True,universally_bounded=False,formal=False,
                model_claim=False,q64_measured=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("owner",type=Path)
    cli.add_argument("audit",type=Path)
    cli.add_argument("pin")
    args=cli.parse_args()
    print(json.dumps(run(args.owner,args.audit,args.pin),sort_keys=True,allow_nan=False))
