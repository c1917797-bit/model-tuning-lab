"""Audit only closed Q64 MMLU pairs using S159's unchanged diagnostic alongside the frozen rule."""
from pathlib import Path
import sys
import json
import subprocess as sp
import cohort144 as c
from smoke57 import need, pin
import mmlu159 as m

SCORER="a3c40c6cbccaf908d093f63cc44843452e1eed44777c47df534325160de4de79"

def aggregate(rows):
    need(rows and [x[0] for x in rows]==list(range(1483,1483+len(rows))),"noncontiguous ordinals")
    stats={}
    for rule in ("frozen","last_line_diagnostic"):
        cols=[(n,a[rule],b[rule]) for n,a,b in rows]
        need(all(type(v) is bool or v is None for n,l,r in cols for v in (l,r)),"grade")
        p,q=[sum(row[i] is True for row in cols) for i in [1,2]]
        stats[rule]=dict(correct=[p,q],missing=[sum(r[i] is None for r in cols) for i in [1,2]],
            right_to_wrong=[n for n,a,b in cols if a and not b],
            wrong_to_right=[n for n,a,b in cols if not a and b],
            loss_pp=100*(p-q)/len(cols),relative_loss_pct=100*(p-q)/p if p else None)
    unequal=[n for n,x,y in rows if x["ids"]!=y["ids"]]
    return dict(count=len(rows),different=unequal,identical=len(rows)-len(unequal),**stats)

def run(d,last):
    pin(Path(m.__file__).resolve(),SCORER)
    home=d/c.QUEUE
    pin(home/"launch.sha256",c.LAUNCH)
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=home,check=True)
    records=c.grade.read_catalog(home)
    need(13<=last<len(records),"MMLU range")
    bundle=c.series.catalog_for(d)
    inventory=[]
    rows=[]
    seen=set()
    for i in range(13,last+1):
        folder=home/f"part-{i:03d}"
        receipt=c.verify_files(folder)
        rec=records[i]
        need(c.read(folder/"plan.json")==rec,"plan")
        t,data=c.series.selected(bundle,i)
        o,rb,w,f,cat,spec,items,idx=data
        need(spec["task"]=="MMLU" and idx==i,"task")
        post=w.planner.S.S
        need(o.ref(post.__file__)==f["sources"]["postprocess"],"frozen grade")
        gold=rb.gold_sources(f)
        grades=[]
        scored=[]
        info=dict(index=i,receipt=receipt)
        for arm in "AB":
            side,meta=c.verify_arm(d,home,folder,i,arm,bundle,rec)
            need(side["owner"] not in seen,"duplicate owner")
            seen.add(side["owner"])
            scored.append(side)
            plan,raw,checks=c.series.reopen(t,arm,d.parent/side["owner"],data)
            extra=[]
            labels=[]
            results=[]
            for (row,ids,txt),check,gr in zip(raw,checks,side["scored"],strict=True):
                key=rb.grade(row,txt,gold,post)
                results.append(key)
                reason=check["finish_reason"]
                need(gr["correct"]==key["correct"] and reason==gr["finish"]
                     and gr["ordinal"]==row["ordinal"] and reason in ("length","stop"),"receipt")
                extra.append((row,ids,txt,reason))
                alt=m.strict_line(txt) if reason=="stop" else None
                labels.append(dict(ordinal=gr["ordinal"],ids=gr["ids"],
                    frozen=key["correct"] if key["prediction"] is not None else None,
                    last_line_diagnostic=alt==key["gold"] if alt is not None else None))
            grades.append(labels)
            info[arm]=dict(owner=meta["owner"],entry=meta["entry"],extra=m.supplemental(extra,results))
        need(c.grade.compare(*scored,i,spec)==c.read(folder/"compare.json"),"original decision")
        for a,b in zip(*grades,strict=True):
            need(a["ordinal"]==b["ordinal"],"pair order")
            rows.append((a["ordinal"],a,b))
        inventory.append(info)
    out=aggregate(rows)
    for j,k in enumerate("AB"):
        need(sum(x[k]["extra"]["correct"] for x in inventory)==out["last_line_diagnostic"]["correct"][j]
             and sum(x[k]["extra"]["unparsed"] for x in inventory)==out["last_line_diagnostic"]["missing"][j],
             "coverage")
    return dict(out,inventory=inventory,formal=False,lossless=False,diagnostic_credit=False)

if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1]).resolve(strict=True),int(sys.argv[2])),
                     sort_keys=True,allow_nan=False))
