"""Evaluate the Q32 wheel against native Q32 on the entire frozen C1 catalog."""
from hashlib import sha256
from pathlib import Path
import json
import os
import subprocess as sp
import sys
from unittest.mock import patch

import smoke150 as deploy
import serial142 as series
import score142 as grade
import queue142 as q
from smoke57 import need, pin, ROLES

SMOKE="7467b95ab08a17929d18966c9314ebe054fd4814a9f4aec5e8d9a6c8ea23774c"
HOME=q.HERE
D=HOME.parent
PREVIOUS=D/"tw150-q32.EerJ5POh"
PEER=D/"tw142-queue.utN3uESI"
TOTALS={"GSM8K":1319,"HumanEval":164,"MMLU":14042}


def tag(i,arm):
    need(type(i) is int and 0<=i<123 and arm in ROLES,"tag")
    return "tw151-c%03d%s"%(i,arm.lower())


def qualify(result):
    need(result["wheel"]==deploy.WHEEL and result["performance"]==deploy.S26
         and result["smoke_only"] and result["all_tasks_preserved"]
         and set(result["tasks"])==set(TOTALS)
         and all(p["count"]==2 and not p["right_to_wrong"] for p in result["tasks"].values()),
         "Q32 smoke gate")


def setup():
    qualify(json.loads(pin(PREVIOUS/"compare.json",SMOKE)))
    t=deploy.setup(D)
    import full_quality_owner as o
    import readback_full_quality as rb
    for m in o,rb:
        need(Path(m.__file__).parent==D.parent.parent/"qwen38-v030-quality-full-ready.ERGCUUjW","reader")
    f,w,catalog,_=o.frozen()
    specs=[r["plan"]["spec"] for r in grade.read_catalog(PEER)]
    need(f["shards"]==specs and f["task_counts"]==TOTALS and
         catalog["execution_plan"]["concurrency"]==1 and
         f["generation"]["thinking_enabled_by_frozen_prompt"] is False,"frozen catalog")
    return t,(o,rb,w,f,catalog)


def select(bundle,i):
    t,data=series.selected(bundle,i)
    need(all(row["prompt_tokens"]+body["max_tokens"]<=33280 for row,body,_ in data[6]),"context")
    return data


def plan(t,data):
    p=series.plan(t,data)
    need(p["smoke"]==SMOKE and p["perf"]==deploy.S26 and p["concurrency"]==1 and
         p["plugins"]==t.old["plugin_hashes"],"Q32 plan")
    return dict(p,wheel=deploy.WHEEL,profile=32)


def catalog(bundle):
    t=bundle[0]
    rows=[]
    cursor=0
    totals=dict.fromkeys(TOTALS,0)
    for i in range(123):
        data=select(bundle,i)
        spec=data[5]
        need(spec["first_ordinal"]==cursor,"coverage")
        cursor+=spec["count"]
        totals[spec["task"]]+=spec["count"]
        rows.append(dict(index=i,plan=plan(t,data),seconds=series.seconds(spec)))
    need(totals==TOTALS and cursor==15525,"total")
    return dict(records=rows,totals=totals,source=grade.CATALOG)


def score(t,data,arm,owner):
    o,rb,w,f,cat,spec,items,i=data
    folder=HOME/f"part-{i:03d}"
    need(owner.name.startswith(tag(i,arm)+".") and q.read(folder/"plan.json")["plan"]==plan(t,data),
         "entry")
    t.q.audit.check_list(owner,folder/(owner.name+".evidence"),full=True)
    entry,answers,checks=series.reopen(t,arm,owner,data)
    proof=deploy.check_workers(t,owner/"candidate") if arm=="B" else None
    env=dict(os.environ,ASCEND_RT_VISIBLE_DEVICES="",TORCH_DEVICE_BACKEND_AUTOLOAD="0",
             HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    out=sp.check_output([entry["argv"][0],"-B",grade.__file__,"decode",str(D)],
        input=json.dumps([a[1] for a in answers]),text=True,timeout=180,env=env)
    need(json.loads(out.strip().splitlines()[-1])==[a[2] for a in answers],"decoder")
    gold=rb.gold_sources(f)
    post=w.planner.S.S
    need(o.ref(post.__file__)==f["sources"]["postprocess"],"frozen postprocess")
    task=spec["task"]
    if task=="HumanEval":
        timed,capsule,suite=grade.he_suite(D,o,f)
    results=[]
    for (row,ids,txt),check in zip(answers,checks,strict=True):
        need(row["task"]==task and row["id"]==check["id"],"identity")
        outcome=None
        missing=False
        if task=="HumanEval":
            case=suite[row["id"]]
            answer=post.human_eval_completion(txt,case["prompt"])["completion"]
            outcome=timed.evaluate(capsule,timed.compose(case,answer))["outcome"]
            need(outcome in ("passed","failed","timed_out"),"protected result")
            correct=outcome=="passed"
        else:
            g=rb.grade(row,txt,gold,post)
            correct=g["correct"]
            missing=g["prediction"] is None if task=="MMLU" else g["answer"]==post.gsm_module().INVALID_ANS
        results.append(dict(ordinal=row["ordinal"],correct=correct,missing=missing,protected=outcome,
            length=len(ids),finish=check["finish_reason"],ids=sha256(w.C.canonical(ids)).hexdigest()))
    return dict(owner=owner.name,arm=arm,index=i,spec=spec,scored=results,proof=proof,
        entry=o.ref(owner/ROLES[arm]/"ENTRY_PLAN.json")["sha256"],
        correct=sum(r["correct"] for r in results),tokens=sum(r["length"] for r in results),
        wheel=entry["wheel"],full=False)


def compare(a,b,i,spec):
    for k,x in zip("AB",(a,b)):
        need(x["arm"]==k and x["owner"].startswith(tag(i,k)+".") and x["index"]==i and
             x["spec"]==spec and not x["full"] and x["wheel"]==(deploy.WHEEL if k=="B" else None),
             "wrong deployment")
        rows=x["scored"]
        start=spec["first_ordinal"]
        need([r["ordinal"] for r in rows]==list(range(start,start+spec["count"])) and
             x["tokens"]==sum(r["length"] for r in rows) and
             x["correct"]==sum(r["correct"] for r in rows),"incomplete shard")
        for r in rows:
            need(type(r["correct"]) is bool and type(r["missing"]) is bool and
                 r["finish"] in ("stop","length") and 0<r["length"]<=2048 and
                 len(r["ids"])==64 and not (r["missing"] and r["correct"]),"score")
            if spec["task"]=="HumanEval":
                need(r["protected"] in ("passed","failed","timed_out") and
                     (r["protected"]=="passed")==r["correct"],"protected grade")
    need(a["proof"] is None and len(set(b["proof"]["pids"]))==4,"worker identity")
    pairs=list(zip(a["scored"],b["scored"],strict=True))
    p,r=a["correct"],b["correct"]
    lost=[x["ordinal"] for x,y in pairs if x["correct"] and not y["correct"]]
    won=[x["ordinal"] for x,y in pairs if y["correct"] and not x["correct"]]
    return dict(task=spec["task"],index=i,count=len(pairs),correct=[p,r],loss_pp=100*(p-r)/len(pairs),
        relative_loss_pct=100*(p-r)/p if p else None,right_to_wrong=lost,wrong_to_right=won,
        identical=sum(x["ids"]==y["ids"] for x,y in pairs),
        missing=[sum(z["missing"] for z in x["scored"]) for x in (a,b)],
        tokens=[a["tokens"],b["tokens"]],non_regression=not lost and r>=p,
        direct_calls=b["proof"]["direct_calls"],formal=False,lossless=False,full=False,concurrency=1)


def main(action,*args):
    bundle=setup()
    t=bundle[0]
    with patch.object(series.s,"make",deploy.make),patch.object(series.s,"MEASURE",deploy.S26),\
         patch.object(series,"SMOKE",SMOKE),patch.object(series,"SCOPE","Q32-S151-frozen-full"),\
         patch.object(t.ctx.mp,"stage",lambda *a:deploy.stage(t,*a)):
        if action=="catalog":
            return catalog(bundle)
        i=int(args[0])
        need(0<=i<123,"shard")
        data=select(bundle,i)
        if action=="plan":
            return plan(t,data)
        arm=args[1]
        name=tag(i,arm)
        if action=="run":
            need(t.h.owner_dir().name.startswith(name+"."),"wrong MAIN owner")
            return series.run(t,arm,data)
        need(action=="score","command")
        return score(t,data,arm,Path(args[2]))


if __name__=="__main__":
    result=main(*sys.argv[1:])
    if result is not None:
        print(json.dumps(result,sort_keys=True,allow_nan=False))
