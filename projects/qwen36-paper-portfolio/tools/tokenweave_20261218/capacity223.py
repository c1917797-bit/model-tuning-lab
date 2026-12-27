"""Check whether waiting longer could increase the second-step complete FIFO prefix.

Counts are an input-only bound for unchunked prompts strictly shorter than one
896-token cache block. No estimate for unknown splits, APC or historical arrival times.
"""
from collections import Counter
import json
from pathlib import Path
import sys

from intake220 import batch_rows, stats
from matrix211 import FINAL
from q64_audit import check, digest, read
from read170 import manifest
from review200 import OLD
from roll187 import STAGES
from align192 import geometry

LIMIT = 8064
OBS = "60e648d06923a601560320e1d431a3b0d446db2a1695ad9e9fa3876689e16499"


def bound(sizes, steps, gap):
    check(sizes and all(n>0 for n in sizes), "lengths")
    if len(steps)<2 or gap or max(sizes)>=896 or steps[0]!=(1,sizes[0],0,0):
        return None
    n,c,d,g = steps[1]
    if (d,g)!=(1,2) or not n or n>=len(sizes) or c!=sum(sizes[1:n+1]):
        return None
    budget = LIMIT-g
    check(c<=budget,"observed volume")
    count, used = 0,0
    for length in sizes[1:]:
        if used+length>budget:
            break
        count+=1
        used+=length
    check(count>=n, "prefix")
    return dict(observed=n,capacity=count,used=c+g,
                next_total=c+g+sizes[n+1] if n+1<len(sizes) else None)


def profiles(l,ref,k):
    old=l.parent/OLD
    counts={}
    check(ref["indices"]==list(STAGES), "order")
    for i,pin in zip(STAGES,ref["receipts"],strict=True):
        job=(l/"tw200-fill.Sf0MITCl" if i<20 else
             old/"tw180-release.PXYluumt" if i<=95 else l/"tw195-resume.4gXHL2fW")
        folder=job/k/f"part-{i:03d}"
        cards=[read(folder/(a+".score.json")) for a in "AB"]
        check(manifest(folder,[s["owner"] for s in cards])==pin,"pair")
        native=(old if i<20 else job.parent)/cards[0]["owner"]/"native"
        plugin=job.parent/cards[1]["owner"]/"candidate"
        x=batch_rows(native,i,cards[0]["scored"])
        y=batch_rows(plugin,i,cards[1]["scored"])
        for a,b in zip(x,y,strict=True):
            label,rec,lost=stats(a,b)
            path=native/f"batch-{a[0]:05d}"/"REQUEST.json"
            check(digest(path)==a[1],"packet")
            sizes=[len(p) for p in read(path)["prompt"]]
            check(len(sizes)==rec["rows"],"width")
            pair=[bound(sizes,item[2],item[3]) for item in (a,b)]
            key="outside"
            if all(pair):
                check(pair[0]["capacity"]==pair[1]["capacity"],"budget mismatch")
                key="-".join("full" if j["observed"]==j["capacity"] else "short" for j in pair)
            counts.setdefault(key,Counter()).update(rec)
    total=sum(counts.values(),Counter())
    check(total["packets"]==439 and total["rows"]==14042 and
          total["changed"]==14042-ref["exact"] and total["lost"]==len(ref["frozen"]["lost"]),"coverage")
    return counts


def inspect(l, v):
    file=v/"review-mmlu.json"
    check(digest(file)==FINAL,"MMLU")
    ref=read(file)["profiles"]
    sample=l/"tw223-first.T9pjAkR1/summary.json"
    check(digest(sample)==OBS,"timing")
    timing=read(sample)["stages"][0]["timing"]["packets"]
    root=l/"tw221-q32-122-v1bbumqt.1PZGQiPH"/"candidate"
    frames=geometry(root)
    observed=[]
    for f,t in zip(frames,timing,strict=True):
        path=root/f"batch-{f['first']:05d}"/"REQUEST.json"
        sizes=[len(p) for p in read(path)["prompt"]]
        row=bound(sizes,f["steps"],f["gap"])
        check(row and f["first"]==t["first"] and row["observed"]==t["second_prefill"]
              and len(sizes)==t["cumulative_second"]==t["size"] and t["late"]==0,"observer")
        observed.append(dict(row,first=f["first"],last_put_minus_return_ns=t["last_put_minus_return_ns"]))
    return dict(observed=observed,profiles={k:profiles(l,ref[k],k) for k in ("32","64")},
                historical_arrival_known=False,accepted=False)


if __name__=="__main__":
    print(json.dumps(inspect(*map(Path,sys.argv[1:])),sort_keys=True,allow_nan=False))
