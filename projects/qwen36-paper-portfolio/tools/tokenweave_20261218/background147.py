"""On yyp only. Post-hoc paired diagnostics of all 26 background cases per wave.

Never add these to frozen smoke or serial scores. Never execute HumanEval
solutions in this reader. Only the original qualified timed capsule may test them.
"""
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import score136
import score57
import score142
import smoke57 as s
from smoke57 import need, pin


def summarize(rows, expected):
    need(len(rows)==26 and len({x["ordinal"] for x in rows})==26, "background coverage")
    need({x["task"] for x in rows}==set(expected), "tasks")
    out={}
    for task,n in expected.items():
        subset=[x for x in rows if x["task"]==task]
        need(len(subset)==n, "task count")
        for r in subset:
            need(len(r["arms"])==2 and all(type(x["correct"]) is bool and
                 x["finish"] in ("stop","length") and not (x["correct"] and x["missing"])
                 for x in r["arms"]), "arm grade")
        a,b=[sum(x["arms"][j]["correct"] for x in subset) for j in (0,1)]
        out[task]=dict(count=n,correct=[a,b],loss_pp=100*(a-b)/n,
            loss_relative_pct=100*(a-b)/a if a else None,
            missing=[sum(x["arms"][j]["missing"] for x in subset) for j in (0,1)],
            timed_out=[sum(x["arms"][j]["protected"]=="timed_out" for x in subset) for j in (0,1)],
            truncated=[sum(x["arms"][j]["finish"]=="length" for x in subset) for j in (0,1)],
            identical=sum(x["first_difference"] is None for x in subset),
            regressions=[x["ordinal"] for x in subset if x["arms"][0]["correct"]
                         and not x["arms"][1]["correct"]],
            gains=[x["ordinal"] for x in subset if x["arms"][1]["correct"]
                   and not x["arms"][0]["correct"]])
    return out


def first(a,b):
    return next((j for j,(x,y) in enumerate(zip(a,b),1) if x!=y),
                min(len(a),len(b))+1 if len(a)!=len(b) else None)


def inspect_wave(d, phase):
    for module, digest in [(score136,"4f3ef19190bdb083ed5bf62a560d660f46ec59bb3e4f082a3d8460b74283d56b"),
                           (score57,"20ff261b678e30649b496eeb7b8f8b622d50b307173c815f7e18b2ac8934adb5"),
                           (score142,"c1ab7d7ca74ea4a20c8e79240b08c006d71f36ee0449608fb5a29a5deaabe642")]:
        pin(Path(module.__file__),digest)
    need(phase in ("57","136"),"historical waves")
    base=phase=="57"
    t=s.setup(d) if base else score136.q.setup(d)
    f=t.f
    m=f.json_file(f.READY)
    gold=f.gold_sources(m)
    post=t.wire.planner.S.S
    need(f.ref(post.__file__)==m["sources"]["postprocess"], "grader")
    cases=[x for x,b in t.batch[0] if not x["score_frozen_smoke"]]
    need(len(cases)==26 and not set(score136.q.ORDINALS)&{x["ordinal"] for x in cases},
         "smoke exclusion")
    if base:
        timed,capsule,suite=score142.he_suite(d,f,m)
    refs={}
    columns=[]
    with (nullcontext() if base else score136.q.wave(t)):
        wave=s.FROZEN
        for arm in ("A","B"):
            check=score57.checked_owner if base else score136.checked
            owner,plan,stats,records=check(d,t,arm)
            need(len(records)==32 and stats["peak_client_inflight"]==32, "C32")
            refs[arm]=dict(owner=owner.name,entry=t.q.digest(owner/s.ROLES[arm]/"ENTRY_PLAN.json"))
            if arm=="B":
                p=subprocess.run([sys.executable,"-B",score57.__file__,"workers",str(d),str(owner)],
                     input=json.dumps(plan),text=True,check=True,timeout=100,stdout=subprocess.PIPE)
                h=json.loads(p.stdout)
                need(h["resident"]==692 and h["ranks"]==4,"worker")
                refs[arm]["worker"]={k:h[k] for k in ("resident","first_projection_rows","vtc_direct_calls")}
            pending=[]
            for (item,body),rec in zip(t.batch[0],records,strict=True):
                if item["score_frozen_smoke"]:
                    continue
                s.check_body(item,body)
                ids,text,eos=t.wire.planner.S.completion(rec["record"],item["task"],
                    dict(id=item["id"],prompt_token_ids=body["prompt"]),m["alias"])
                pending.append((ids,text,eos["finish_reason"]))
            env=dict(os.environ,ASCEND_RT_VISIBLE_DEVICES="",TORCH_DEVICE_BACKEND_AUTOLOAD="0",
                     HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
            p=subprocess.run([plan["argv"][0],"-B",score142.__file__,"decode",str(d)],
                   input=json.dumps([y[0] for y in pending]),text=True,check=True,timeout=175,
                   stdout=subprocess.PIPE,env=env)
            need(json.loads(p.stdout.strip().splitlines()[-1])==[x[1] for x in pending],"decode")
            col=[]
            for item,(ids,text,finish) in zip(cases,pending,strict=True):
                task=item["task"]
                outcome=None
                if task=="HumanEval":
                    need(base,"no code outside qualified suite")
                    case=suite[item["id"]]
                    completion=post.human_eval_completion(text,case["prompt"])["completion"]
                    outcome=timed.evaluate(capsule,timed.compose(case,completion))["outcome"]
                    need(outcome in ("passed","failed","timed_out"),"inconclusive protected test")
                    ok=outcome=="passed"
                    missing=False
                else:
                    g=f.grade(item,text,gold,post)
                    missing=g["prediction"] is None if task=="MMLU" else g["answer"]==post.gsm_module().INVALID_ANS
                    ok=g["correct"]
                col.append((ids,dict(correct=ok,missing=missing,finish=finish,protected=outcome,
                                      length=len(ids),digest=sha256(t.wire.C.canonical(ids)).hexdigest())))
            columns.append(col)
    rows=[dict(ordinal=item["ordinal"],task=item["task"],first_difference=first(a[0],b[0]),arms=[a[1],b[1]])
          for item,a,b in zip(cases,*columns,strict=True)]
    expected=dict(GSM8K=8,HumanEval=4,MMLU=14) if base else dict(MMLU=26)
    return dict(phase=phase,wave=wave,refs=refs,tasks=summarize(rows,expected),rows=rows,
                post_hoc=True,smoke_credit=False,full_credit=False,formal=False,lossless=False)


if __name__=="__main__":
    print(json.dumps(inspect_wave(Path(sys.argv[1]).resolve(strict=True),sys.argv[2]),
                     sort_keys=True,allow_nan=False))
