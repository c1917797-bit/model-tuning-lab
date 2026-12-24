"""Audit one deployment's MMLU pairs across both MAIN windows. Offline only.

Use the original per-profile working directory and put the Git tools on
PYTHONPATH. Never infer a missing arm from the other deployment.
"""
from contextlib import ExitStack
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess as sp
import sys
from unittest.mock import patch

import cohort144 as c
import extra160 as extra
import renew164 as renewal
from smoke57 import ROLES, need, pin

OLD="abd9435270d13a8f35046dfc0c707db9074b77dbf9694a5a84ce16e76757c482"
NEW="b68cf49939a203cf0f90c377cb241ba7402f17e578cedc6824d6ca3748c1f01c"


def locate(old,new,k,i):
    a=old/f"part-{i:03d}"
    b=new/str(k)/a.name
    need(not a.is_symlink() and not b.is_symlink() and a.exists()!=b.exists(),"missing or duplicate shard")
    folder=a if a.exists() else b
    need((folder/"results.sha256").is_file(),"incomplete")
    return folder,folder==b


def match(x,y):
    need(x["ordinal"]==y["ordinal"],"case order")
    return all(x[k]==y[k] for k in ("ids","text","finish"))


def within(scope,owner,renewed):
    w=json.loads(pin(scope/"window.json",renewal.W if renewed else OLD))
    a,b=[datetime.fromisoformat((owner/key).read_text().strip()) for key in
         ("started_target_clock","ended_target_clock")]
    need(datetime.fromisoformat(w["utc_start"])<=a<b<=datetime.fromisoformat(w["utc_stop"]),
         "owner clock")
    return int((b-a).total_seconds())


def read_arm(t,data,scope,folder,home,i,k,arm,renewed):
    o,rb,w,f,cat,spec,items,idx=data
    g=c.read(folder/(arm+".score.json"))
    name=("tw151-c" if k==32 else "tw142-s")+f"{i:03d}"+arm.lower()
    owner,=scope.glob(name+".*")
    need(owner.name==g["owner"] and g["arm"]==arm and idx==g["index"]==i and g["spec"]==spec,"owner")
    seconds=within(scope,owner,renewed)
    t.q.audit.check_list(owner,folder/(owner.name+".evidence"),full=True)
    root=owner/ROLES[arm]
    with patch.object(t.ctx,"scope",scope):
        plan,answers,checks=c.series.reopen(t,arm,owner,data)
    need(c.digest(root/"ENTRY_PLAN.json")==g["entry"] and plan["concurrency"]==1 and
         plan["common_window"]==(renewal.W if renewed else OLD),"binding")
    if arm=="B":
        if k==32:
            import full151
            proof=full151.deploy.check_workers(t,root)
        else:
            proof=json.loads(sp.check_output([sys.executable,"-B",str(home/"score142.py"),
                    "workers",str(renewal.q.D),str(owner)],cwd=home,timeout=100))
            need(proof["resident"]==692 and len(set(proof["pids"]))==4,"workers")
        need(proof==g["proof"],"plugin")
    post=w.planner.S.S
    need(o.ref(post.__file__)==f["sources"]["postprocess"],"frozen grade")
    gold=rb.gold_sources(f)
    labels=[]
    for (row,ids,txt),check,gr in zip(answers,checks,g["scored"],strict=True):
        key=rb.grade(row,txt,gold,post)
        reason=check["finish_reason"]
        need(row["task"]=="MMLU" and row["ordinal"]==gr["ordinal"] and
             check["id"]==row["id"] and reason==gr["finish"] and reason in ("stop","length")
             and len(ids)==check["tokens"]==gr["length"] and
             hashlib.sha256(w.C.canonical(ids)).hexdigest()==gr["ids"] and
             key["correct"] is gr["correct"],"response or frozen decision")
        alt=extra.m.strict_line(txt) if reason=="stop" else None
        labels.append(dict(ordinal=gr["ordinal"],ids=gr["ids"],text=txt,finish=reason,
                    frozen=key["correct"] if key["prediction"] is not None else None,
                    last_line_diagnostic=alt==key["gold"] if alt is not None else None))
    transport=g if k==32 else c.read(folder/(arm+".json"))
    need(transport["arm"]==arm and len(labels)==spec["count"] and sum(v["correct"] for v in g["scored"])==g["correct"]
         and sum(v["length"] for v in g["scored"])==transport["tokens"],"totals")
    return g,labels,dict(owner=owner.name,entry=g["entry"],seconds=seconds,**c.geometry(root))


def audit(k,new,last):
    q=renewal.q
    home=renewal.HOME[k]
    need(q.HERE==home==Path.cwd() and 13<=last<123 and new.parent==q.R.parent,"scope")
    pin(Path(extra.m.__file__).resolve(),extra.SCORER)
    q.verify(home,renewal.PINS[k])
    q.checked(new,NEW)
    recs=json.loads(pin(home/"catalog.json",renewal.CAT[k]))["records"]
    pairs=[]
    rows=[]
    history=[]
    switches=False
    with ExitStack() as stack:
        if k==32:
            import full151 as f
            import cohort156
            verify=cohort156.manifest
            compare=f.compare
            bundle=f.setup()
            for obj,attr,value in ((f.series.s,"make",f.deploy.make),(f.series.s,"MEASURE",f.deploy.S26),
                                   (f.series,"SMOKE",f.SMOKE),(f.series,"SCOPE","Q32-S151-frozen-full")):
                stack.enter_context(patch.object(obj,attr,value))
        else:
            verify=c.verify_files
            compare=c.grade.compare
            bundle=c.series.catalog_for(q.D)
        for i in range(13,last+1):
            folder,renewed=locate(home,new,k,i)
            need(renewed or not switches,"reversed window order")
            switches=renewed
            scope=new if renewed else q.R
            meta=dict(index=i,receipt=verify(folder),renewed=renewed)
            t,data=c.series.selected(bundle,i)
            spec=data[5]
            rec=recs[i]
            need(spec["task"]=="MMLU" and (rec["index"]==i and spec==rec["plan"]["spec"]) and c.read(folder/"plan.json")==rec
                 and (f.plan(t,data) if k==32 else c.series.plan(t,data))==rec["plan"],"plan")
            a,aa,meta["A"]=read_arm(t,data,scope,folder,home,i,k,"A",renewed)
            b,bb,meta["B"]=read_arm(t,data,scope,folder,home,i,k,"B",renewed)
            need(c.read(folder/"compare.json")==compare(a,b,i,spec),"decision")
            pairs.extend(zip(a["scored"],b["scored"],strict=True))
            rows.extend((x["ordinal"],x,y) for x,y in zip(aa,bb,strict=True))
            history.append(meta)
    result=c.tally(pairs,c.TASKS["MMLU"])
    diagnostics=extra.aggregate(rows)
    need(diagnostics["frozen"]["correct"]==result["correct"] and
         diagnostics["identical"]==result["identical"],"pair mismatch")
    return dict(profile=k,task="MMLU",official=result,formats=diagnostics,
                response_differences=[n for n,x,y in rows if not match(x,y)],
                history=history,concurrency=1,formal=False,lossless=False,diagnostic_credit=False)


if __name__=="__main__":
    k,n,last=sys.argv[1:]
    print(json.dumps(audit(int(k),Path(n).resolve(strict=True),int(last)),sort_keys=True,allow_nan=False))
