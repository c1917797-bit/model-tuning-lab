"""Bind all remaining D changes in the selected Q32 shards to native wire evidence."""
from pathlib import Path
import json
import sys
from q64_audit import check, digest, read
from boundary216 import CONTROLS
from cross213 import source, rows, diff, TRIAL
from proof215 import CROSS, inspect as prior
from loss208 import first_diff

PIN={
    71:("tw217-check.jbUEJegQ/71.json","ac838b26735cc347a6d8a4a5e4c29faaa215dab4ec33b66780339f6d6c1336d3"),
    122:("tw216-boundary.7ThdbqrL/report.json","9587753178f23cb056bf3d4f2ecbdf6040cce3d7dfcc41557eeb87a7f407752c")
}


def coverage(expected,actual):
    check(set(expected)==set(actual)==set(PIN),"groups")
    seen=set()
    for i,ids in expected.items():
        check(len(ids)==len(set(ids)) and len(actual[i])==len(ids) and
              set(ids)==set(actual[i]) and not set(ids)&seen,"mismatch or duplicated request")
        seen.update(ids)
    return sorted(seen)


def inspect(l):
    summary=prior(l)["profiles"][32]
    cross=l/"tw215-check.GyBahmu2/cross.json"
    check(digest(cross)==CROSS,"cross")
    expect={x["index"]:x["introduced"]+x["unresolved"] for x in read(cross)["rows"]
            if x["profile"]==32 and x["introduced"]+x["unresolved"]}
    actual={}
    table={}
    for i,(path,pin) in PIN.items():
        check(digest(l/path)==pin,"native comparison")
        comparison=read(l/path)
        name,key,_,n=CONTROLS[i]
        job=l/name
        check(digest(job/"launch.sha256")==key and read(job/"terminal.json")==dict(formal=False,lossless=False)
              and not (job/"failure.json").exists(),"closure")
        src=source(l,i)
        part=src/"32"/f"part-{i:03d}"
        trial=l/TRIAL/f"audit32-{i}.json"
        data=next(x for x in read(cross)["rows"] if x["profile"]==32 and x["index"]==i)
        check(digest(trial)==data["receipt"],"D trial")
        d=read(trial)
        af,a=rows(src.parent/read(part/"A.score.json")["owner"]/"native")
        controllers={}
        for role,h in zip("BD",comparison["receipts"],strict=True):
            receipt=job/f"audit{role}.json"
            check(digest(receipt)==h,"native audit")
            s=read(receipt)
            check(s["role"]==role and s["launch"]==key and s["original"]==digest(part/"results.sha256")
                  and s["cache"]==632320 and s["full_steps"] and s["exact"]==n,"original")
            cf,c=rows(l/s["owner"]/"diagnostic")
            ref=src.parent/read(part/"B.score.json")["owner"] if role=="B" else l/d["owner"]
            f,t=rows(ref/"candidate")
            check(cf==f and [(x["first"],x["request"]) for x in af]==[(x["first"],x["request"]) for x in f]
                  and len(c)==n and not diff(c,t),"controlled outputs")
            check(sorted(diff(a,c))==s["changed"]==s["reproduced"],"controlled changes")
            controllers[role]=c
        b,t=controllers["B"],controllers["D"]
        actual[i]=sorted(diff(a,t))
        check(sorted(diff(b,t))==comparison["different"],"cross layout")
        changed=diff(a,t)
        table[i]=dict(size=n,B_changed=len(diff(a,b)),D_changed=len(changed),D_tokens=sum(len(x[0]) for x in t.values()),
                      B_tokens=sum(len(x[0]) for x in b.values()),B_D_different=len(diff(b,t)),
                      not_moved=comparison["changed_without_moving"],
                      first_D_vs_A={j:first_diff(a[j][0],t[j][0]) for j in sorted(changed)})
    changes=coverage(expect,actual)
    check(len(changes)==summary["different"] and set(summary["lost"])<=set(changes),"D losses")
    return dict(controlled=table,reproduced=len(changes),free_losses=summary["lost"],
                free_changed=summary["different"],free_exact=summary["exact"],
                formal=False,lossless=False)


if __name__=="__main__":
    print(json.dumps(inspect(Path(sys.argv[1])),sort_keys=True))
