"""Cross-check S141 frozen GSM8K responses, scores and engine step boundaries on yyp."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import full141 as run
from risk138 import PAT
from smoke57 import need, pin, ROLES
import score141


def geometry(log, raw):
    # This first shard consists of short prompts, then a retirement barrier.
    rows = [tuple(map(int, row)) for row in PAT.findall(log)]
    need(rows and len(rows)==log.count("Iteration(") and
         all(r[0]==j for j,r in enumerate(rows)), "iteration continuity")
    steps=[]
    for _,p,c,d,g in rows:
        if (p,d,g)==(1,0,0) and c>0:
            steps.append([c,0])
        else:
            need(steps and (p,c,d,g)==(0,0,1,2), "unexpected engine batch")
            steps[-1][1]+=1
    need(len(steps)==len(raw), "one prefill per request including retirement")
    for (prompt,decode),usage in zip(steps,raw,strict=True):
        cached=usage["prompt_tokens_details"]["cached_tokens"]
        returned=usage["completion_tokens"]
        need(type(cached) is int and cached>=0 and prompt+cached==usage["prompt_tokens"]
             and 0<returned<=2048 and usage["total_tokens"]==returned+prompt+cached,
             "row accounting")
    need(steps[-1][1]==0 and raw[-1]["completion_tokens"]==1, "barrier")
    return steps[:-1]


def first_difference(x,y):
    return next((j for j,(a,b) in enumerate(zip(x,y),1) if a!=b),
                None if len(x)==len(y) else 1+min(len(x),len(y)))


def reopen(d, arm, t, data):
    stage=d/score141.DIR
    listing=pin(stage/"launch.sha256",score141.LAUNCH).decode().splitlines()
    for line in listing:
        h,name=line.split()
        pin(stage/name,h)
        if name.endswith(".py"):
            pin(Path(__file__).parent/name,h)
    work=d/"tw141-score.rfc2A5aT"
    for line in pin(work/"launch.sha256",
            "d99b7e077a3551a63ec9fb5a34f4da626a0243a6c13673c340fb007781ba2219").decode().splitlines():
        h,name=line.split()
        pin(work/name,h)
        if name.endswith(".py"):
            pin(Path(__file__).parent/name,h)
    o,rb,w,f,cat,spec,items=data
    owner,=d.parent.glob("tw141-q1"+arm.lower()+".*")
    evidence=stage/(owner.name+".evidence")
    t.q.audit.check_list(owner,evidence,full=True)
    plan,answers,checks=run.reopen(t,arm,owner,data)
    argv=plan["argv"]
    need(json.loads(argv[argv.index("--speculative-config")+1])==
         {"method":"qwen3_5_mtp","num_speculative_tokens":1} and
         json.loads(argv[argv.index("--compilation-config")+1])["cudagraph_mode"]=="FULL_DECODE_ONLY",
         "deployment flags")
    root=owner/ROLES[arm]
    score_file=work/"grades"/(arm+".json")
    graded=json.loads(score_file.read_bytes())
    need(graded["owner"]==owner.name and graded["spec"]==spec and graded["arm"]==arm
         and graded["entry"]==o.ref(root/"ENTRY_PLAN.json")["sha256"]
         and graded["task"]=="GSM8K" and not graded["full"], "grade binding")
    post=w.planner.S.S
    need(o.ref(post.__file__)==f["sources"]["postprocess"], "scorer")
    gold=rb.gold_sources(f)
    invalid=post.gsm_module().INVALID_ANS
    errors=[]
    series=[]
    verdict=[]
    seconds=0.
    for j,((row,ids,txt),check,gr) in enumerate(zip(answers,checks,graded["scored"],strict=True)):
        leaf=root/"shard-000"/("case-%05d"%j)
        raw=json.loads((leaf/"HTTP_BODY.raw").read_bytes())
        seconds+=json.loads((leaf/"HTTP_WIRE.json").read_bytes())["elapsed_seconds"]
        series.append(raw["usage"])
        scored=rb.grade(row,txt,gold,post)
        grade=scored["correct"]
        if not grade:
            errors.append(dict(ordinal=j,finish=check["finish_reason"],length=len(ids),
                               parsed=scored["answer"]!=invalid))
        need(gr==dict(ordinal=j, length=len(ids), correct=grade, finish=check["finish_reason"],
                      ids=sha256(w.C.canonical(ids)).hexdigest())
             and row["ordinal"]==j and len(ids)==check["tokens"]==raw["usage"]["completion_tokens"]
             and raw["usage"]["prompt_tokens"]==row["prompt_tokens"], "scored order or length")
        verdict.append(grade)
    need(len(verdict)==128 and sum(verdict)==graded["correct"], "score")
    series.append(json.loads((root/"retirement-barrier/HTTP_BODY.raw").read_bytes())["usage"])
    steps=geometry((root/"server.stdout").read_text(errors="replace"),series)
    report=dict(owner=owner.name,correct=sum(verdict),count=len(verdict),
                evidence=o.ref(evidence)["sha256"],entry=graded["entry"],scores=o.ref(score_file)["sha256"],
                errors=errors,
                finish=dict(Counter(x["finish_reason"] for x in checks)),
                eos_observed=sum(x["returned_eos"] is True for x in checks),
                prompt=sum(x["prompt_tokens"] for x in series[:-1]),prefilled=sum(x[0] for x in steps),
                decode_steps=sum(x[1] for x in steps),mixed=0,seconds=seconds,
                tokens=sum(x["completion_tokens"] for x in series[:-1]))
    report["cached"]=report["prompt"]-report["prefilled"]
    return report,steps,answers,graded


def audit(d, paired):
    t,data=run.selected(d)
    m,steps,answers,a=reopen(d,"A",t,data)
    result=dict(A=m,formal=False,lossless=False,paired=paired,full=False,shard=0)
    if paired:
        n,other,candidate,b=reopen(d,"B",t,data)
        delta=score141.compare(a,b)
        need(delta==json.loads((d/"tw141-score.rfc2A5aT/grades/compare.json").read_bytes()),"comparison")
        diffs=[]
        for j,(x,y) in enumerate(zip(answers,candidate,strict=True)):
            need(x[0]==y[0],"inputs")
            first=first_difference(x[1],y[1])
            if first is not None:
                diffs.append(dict(ordinal=j,position=first))
        need(128-len(diffs)==delta["identical"],"ID agreement")
        result.update(B=n,metrics=delta,first_differences=diffs,
                      step_differences=[j for j,(x,y) in enumerate(zip(steps,other,strict=True)) if x!=y])
    return result


if __name__=="__main__":
    need(len(sys.argv)==3 and sys.argv[2] in ("A","pair"),"arguments")
    print(json.dumps(audit(Path(sys.argv[1]).resolve(strict=True),sys.argv[2]=="pair"),
                     sort_keys=True,allow_nan=False))
