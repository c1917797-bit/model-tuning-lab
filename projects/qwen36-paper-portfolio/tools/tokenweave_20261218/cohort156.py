"""Audit closed Q32 task pairs on yyp, using the original S151 modules.

No inference, new generations or execution of model-generated code. Read only
sealed pairs in catalog order. Keep C1 and mixed-path conclusions separate.
"""
import json
from hashlib import sha256
from pathlib import Path
import subprocess as sp
import sys
from unittest.mock import patch

import cohort144 as common
import full151 as f
import queue151 as gate
from smoke57 import need, pin, ROLES

QUEUE="tw151-q32.5V4GBBzv"
LAUNCH="e9257e668e707d2adb096bb4669372d0c06c8d8587e93dc52a19b3a60c6bc16d"


def manifest(folder):
    listing=folder/"results.sha256"
    files={"plan.json","A.log","B.log","A.score.json","B.score.json","compare.json"}
    for side in "AB":
        owner=common.read(folder/(side+".score.json"))["owner"]
        need(Path(owner).name==owner and "/" not in owner and chr(92) not in owner,"owner")
        files.add(owner+".evidence")
    for line in listing.read_text().splitlines():
        value,name=line.split("  ",1)
        need(name in files and not (folder/name).is_symlink(),"extra or duplicate receipt")
        files.remove(name)
        pin(folder/name,value)
    need(not files and not listing.is_symlink(),"incomplete receipts")
    return common.digest(listing)


def verify(t,data,folder,i,arm,score,buckets):
    o,rb,w,frozen,_,spec,_,index=data
    owner,=t.ctx.scope.glob(f.tag(i,arm)+".*")
    need(index==i and owner.name==score["owner"] and common.read(owner/"exit_code")==0,"owner")
    root=owner/ROLES[arm]
    evidence=folder/(owner.name+".evidence")
    t.q.audit.check_list(owner,evidence,full=True)
    entry,answers,checks=f.series.reopen(t,arm,owner,data)
    need(entry["spec"]==spec and entry["concurrency"]==1 and entry["wheel"]==score["wheel"]
         and common.digest(root/"ENTRY_PLAN.json")==score["entry"],"wrong deployment")
    if arm=="B":
        need(f.deploy.check_workers(t,root)==score["proof"],"worker proof")
    post=w.planner.S.S
    need(o.ref(post.__file__)==frozen["sources"]["postprocess"],"frozen scorer")
    gold=rb.gold_sources(frozen)
    task=spec["task"]
    invalid=post.gsm_module().INVALID_ANS if task=="GSM8K" else None
    for (row,ids,txt),check,gr in zip(answers,checks,score["scored"],strict=True):
        need(row["task"]==task and row["id"]==check["id"] and row["ordinal"]==gr["ordinal"]
             and check["finish_reason"]==gr["finish"] and len(ids)==check["tokens"]==gr["length"]
             and sha256(w.C.canonical(ids)).hexdigest()==gr["ids"],"response binding")
        parsed=None
        if task=="HumanEval":
            need(not gr["missing"],"execution record")
        else:
            parsed=rb.grade(row,txt,gold,post)
            missing=parsed["prediction"] is None if task=="MMLU" else parsed["answer"]==invalid
            need(gr["missing"] is missing,"parser status")
        common.classify(buckets,arm,task,gr,parsed,invalid)
    return dict(owner=owner.name,entry=score["entry"],evidence=common.digest(evidence),
                inventory=common.digest(owner/"SHA256SUMS"),**common.geometry(root))


def aggregate(records,pairs):
    groups={task:[] for task in f.TOTALS}
    need(0<len(pairs)<=len(records),"pair count")
    cursor=0
    owners=set()
    calls=0
    for i,(a,b,report) in enumerate(pairs):
        spec=records[i]["plan"]["spec"]
        need(records[i]["index"]==i and spec["first_ordinal"]==cursor
             and f.compare(a,b,i,spec)==report,"catalog or comparison")
        for score in a,b:
            need(score["owner"] not in owners,"reused owner")
            owners.add(score["owner"])
        calls+=report["direct_calls"]
        for x,y in zip(a["scored"],b["scored"],strict=True):
            need(x["ordinal"]==y["ordinal"]==cursor,"case order")
            groups[spec["task"]].append((x,y))
            cursor+=1
    stats={k:common.tally(rows,f.TOTALS[k]) for k,rows in groups.items() if rows}
    return dict(by_task=stats,paired_shards=len(pairs),paired_cases=cursor,
                remaining=sum(f.TOTALS.values())-cursor,concurrency=1,profile=32,
                direct_calls=calls,all_cases_read=cursor==sum(f.TOTALS.values()) and len(pairs)==123,
                humaneval_reexecuted=False,mixed_path_verified=False,formal=False,lossless=False)


def audit(d,count):
    home=d/QUEUE
    need(f.HOME==home and f.D==d and Path(f.__file__).parent==home,"use staged Q32 modules")
    pin(home/"launch.sha256",LAUNCH)
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=home,check=True)
    records=json.loads(pin(home/"catalog.json",gate.CATALOG))["records"]
    need(len(records)==123 and 1<=count<=len(records),"prefix")
    bundle=f.setup()
    t=bundle[0]
    pairs=[]
    inventory=[]
    buckets={}
    with patch.object(f.series.s,"make",f.deploy.make),patch.object(f.series.s,"MEASURE",f.deploy.S26),\
         patch.object(f.series,"SMOKE",f.SMOKE),patch.object(f.series,"SCOPE","Q32-S151-frozen-full"),\
         patch.object(t.ctx.mp,"stage",lambda *a:f.deploy.stage(t,*a)):
        for i in range(count):
            folder=home/f"part-{i:03d}"
            receipt=manifest(folder)
            data=f.select(bundle,i)
            need(records[i]==common.read(folder/"plan.json") and
                 records[i]["plan"]==f.plan(t,data),"frozen plan")
            scores=[]
            meta=dict(index=i,receipt=receipt)
            for arm in "AB":
                score=common.read(folder/(arm+".score.json"))
                meta[arm]=verify(t,data,folder,i,arm,score,buckets)
                scores.append(score)
            pairs.append((*scores,common.read(folder/"compare.json")))
            inventory.append(meta)
    return dict(aggregate(records,pairs),inventory=inventory,breakdown=buckets)


if __name__=="__main__":
    d,n=sys.argv[1:]
    print(json.dumps(audit(Path(d).resolve(strict=True),int(n)),sort_keys=True,allow_nan=False))
