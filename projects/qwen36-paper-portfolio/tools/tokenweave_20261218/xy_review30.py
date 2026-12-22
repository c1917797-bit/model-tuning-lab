"""Independently verify the XY shape sweep. Reads only, never imports torch."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import argparse
import hashlib
import json
import math

SHAPES={
 "llama2": [(4096,12288),(4096,4096),(4096,22016),(11008,4096)],
 "qwen2": [(3584,4608),(3584,3584),(3584,37888),(18944,3584)],
 "q38": [(5120,4096),(5120,3584),(1536,5120),(5120,8704),(4352,5120)]
}


def require(b):
    if not b:
        raise ValueError("invalid or incomplete XY sweep")


def exact(v):
    ok=v["finite"] is True and v["bf16_mismatches"]==0
    require(v["exact"] is ok)
    return ok


def clock(v,r,count):
    xs=v["device_ms"]
    require(len(xs)==count and all(math.isfinite(x) and x>0 for x in xs))
    require(median(xs)==v["median_ms"] and v["useful_flops"]==2*r["m"]*r["n"]*r["k"])
    return median(xs)


def audit(d):
    require(d["complete"] is True and not d["quick"] and d["synthetic"] is True)
    suite=d["suite"]
    train={1,16,128,256,512,1024,2048,4096}
    if suite=="q38":
        train.update((2304,2346,2576,2592,2610,2688))
    test={((m+127)//128)*128-15 for m in train}
    require(train.isdisjoint(test) and d["groups"]==[1,4,8] and d["repeats"]==4)
    clusters=defaultdict(list)
    totals={}
    lookup={}
    wins=[]
    for phase,heights in (("calibration",train),("holdout",test)):
        rows=d[phase]
        expected={(m,k,n) for k,n in SHAPES[suite] for m in heights}
        require(len(expected)==len(rows) and {(r["m"],r["k"],r["n"]) for r in rows}==expected)
        attempted=passed=faster=0
        for r in rows:
            key=r["k"],r["n"],(r["m"]+127)//128*128
            require(key[2]==r["rounded_m"])
            selected=lookup.get(key)
            require(r["selected"]==selected)
            groups=[1,4,8] if phase=="calibration" else ([] if selected is None else [selected])
            require(set(r["cases"])=={str(g) for g in groups})
            ref=clock(r["native"],r,4)
            require(len(r["native_checks"])==4)
            stable=all([exact(c) for c in r["native_checks"]])
            require(r["native_stable"] is stable)
            ratios={}
            for g in groups:
                c=r["cases"][str(g)]
                attempted+=1
                valid=exact(c["preflight"])
                if valid:
                    require(len(c["timed_checks"])==4)
                    valid=all([exact(x) for x in c["timed_checks"]]) and stable
                require(c["exact"] is valid)
                if valid:
                    val=clock(c["timing"],r,4)
                    require(math.isclose(c["delta_pct"],100*(ref/val-1),abs_tol=1e-8))
                    ratios[g]=val/ref
                    passed+=1
                    faster+=int(val<ref)
            if phase=="calibration":
                clusters[key].append(ratios)
            else:
                hit=selected in ratios and ratios[selected]<1 and all(v[selected]<1 for v in clusters[key])
                require(r["route"]==("group_"+str(selected) if hit else "native"))
                if hit:
                    wins.append([*key, r["m"],selected])
        totals[phase]=dict(shapes=len(rows),attempted=attempted,exact=passed,exact_faster=faster)
        if phase=="calibration":
            for key,group in clusters.items():
                scores={g:sum(math.log(v[g]) for v in group)/len(group)
                        for g in [1,4,8] if all(g in v for v in group)}
                if scores:
                    lookup[key]=min(scores,key=scores.get)
    require(len(wins)==d["active_holdouts"]==len(d["table"]["entries"]))
    return dict(suite=suite,counts=totals,eligible=wins,formal=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("reports",type=Path,nargs="+")
    for p in cli.parse_args().reports:
        b=p.read_bytes()
        print(json.dumps(dict(sha256=hashlib.sha256(b).hexdigest(),**audit(json.loads(b))),
                         sort_keys=True,allow_nan=False))
