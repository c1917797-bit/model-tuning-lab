"""Audit only completed MMLU pairs across the S194/S195 handoff, never combine build scores."""
from collections import Counter
import json
from pathlib import Path
import sys

from matrix197 import cells, packets
from q64_audit import check, digest, read
from review195 import pair
from roll187 import STAGES, interval, snapshot, summarize

LAUNCH="f6b5758e8d1f7819f2dcbbd80ecdde55df389afb50abfc9f013b8e5b10d0b434"
SPLIT={"32":list(range(74,96,3)),"64":list(range(74,96,3))}


def boundary(t):
    check(t in STAGES and t>=98,"incomplete old window")
    return STAGES[3:STAGES.index(t)+1]


def audit(old,job,t):
    check(digest(job/"launch.sha256")==LAUNCH,"job")
    report=read(job/"handoff.json")
    check(report["sealed"]==SPLIT and report["partial"]=={} and not report["accepted"],"handoff")
    mapping=read(job/"map.json")
    stages=boundary(t)
    builds={}
    totals={k:Counter() for k in ("native","32","64")}
    findings=[]
    for k in (32,64):
        snap=snapshot(old,mapping,k)
        check(snap["through"]==95,"unexpected predecessor")
        builds[str(k)]=snap["builds"]
    extra={32:[],64:[]}
    for i in stages:
        source=old if i<=95 else job
        geometry=[]
        answers=[]
        for k in (32,64):
            folder=source/str(k)/f"part-{i:03d}"
            key=digest(folder/"results.sha256")
            if i>95:
                row=pair(old,job,mapping,k,i,False)
                check(row==read(job/f"q{k}-{i:03d}.result.json"),"saved result")
                extra[k].append(row)
            else:
                history=builds[str(k)][1]
                check(key==history["receipts"][history["indices"].index(i)],"old result")
            for arm in "AB":
                records=read(folder/(arm+".score.json"))["scored"]
                frame=packets(source,k,i,arm)
                check(not frame or sorted(frame)==[x["ordinal"] for x in records],"boundary")
                geometry.append(frame)
                answers.append(records)
            check(key==digest(folder/"results.sha256"),"receipt changed")
        group=cells(geometry,answers)
        for label in totals:
            totals[label].update(group[label])
        findings.append(dict(index=i,counts=group))
    for k,items in extra.items():
        key=str(k)
        stats=totals[key]
        old_stats=builds[key][-1]
        new=summarize(items)
        check(new["version"]==old_stats["version"]=="0.2.0","build")
        check(old_stats["count"]+new["count"]==stats["rows"]==interval(t)[1]-896
              and stats["rows"]-stats["changed"]==old_stats["exact"]+new["exact"],"denominator")
        builds[key].append(new)
    return dict(through=t,covered=interval(t)[1],remaining=14042-interval(t)[1],
                totals=totals,profiles=builds,findings=findings,accepted=False,formal=False)


if __name__=="__main__":
    h,u,t=sys.argv[1:]
    print(json.dumps(audit(Path(h),Path(u),int(t)),sort_keys=True,allow_nan=False))
