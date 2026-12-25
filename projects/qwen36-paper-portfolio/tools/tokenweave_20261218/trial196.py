"""One isolated free-admission MMLU diagnostic. Never changes release180."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess as sp
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
JOB=HERE.parent/"tw180-release.PXYluumt"
sys.path.insert(0,str(JOB))
import release180 as s
from release180 import batch,r,q,need,u

TOOLS=q.R.parent.parent/"model-tuning-lab"/"projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
PIN="be93f09511ec13fb6ae869d53d8f2a46f55dc02768030a856c37fcbbbd34adea"
PINS={32:"3bb1b488c1a58faf9a05f752aad76108486b4b0e7577be94d7dee1d60d6d7ed3"}


def entry(t,data,k,root,port,key):
    p,env=s.entry(t,data,k,root,port,key)
    extra=dict(PYTHONPATH=str(HERE/"site")+os.pathsep+str(u.SITE),
               VLLM_PLUGINS=env["VLLM_PLUGINS"]+",q196_burst",Q196_TRACE=str(root/"burst.jsonl"))
    env.update(extra)
    p["plugin_env"].update(extra)
    p.update(stage="S196-burst",diagnostic_only=True,burst_manifest=key)
    return p,env


def geometry(root):
    code="from shapes188 import *; print(json.dumps(geometry(Path(sys.argv[1]))))"
    return json.loads(sp.check_output([q.PREFIX,"-B","-c",code,str(root)],cwd=TOOLS,timeout=60))


def report(t,data,k,key,name,part):
    owner,=r.N.glob(name+".*")
    root=owner/"candidate"
    frames=geometry(root)
    need(len(frames)==12,"geometry")
    references=[q.read(part/(a+".score.json")) for a in "AB"]
    rows=[]
    for arm,prior in zip(("native","candidate"),references,strict=True):
        source=geometry(r.N/prior["owner"]/arm)[:12]
        need([x["request"] for x in frames]==[x["request"] for x in source],"prompts")
        rows.append([x["prefill"]==y["prefill"] and x["gap"]==y["gap"]
                     for x,y in zip(frames,source,strict=True)])
    score=s.audit173.audit(t,data,k,owner,key)
    trace=[json.loads(line) for line in (root/"burst.jsonl").read_text().splitlines()]
    need(trace and len({e["pid"] for e in trace})==1,"activity")
    matches=[]
    for ref in references:
        pairs=list(zip(ref["scored"][:384],score["scored"],strict=True))
        need(len(pairs)==384 and all(x["ordinal"]==y["ordinal"] for x,y in pairs),"order")
        matches.append(dict(exact=sum(x["ids"]==y["ids"] for x,y in pairs),
          different=[x["ordinal"] for x,y in pairs if x["ids"]!=y["ids"]],
          frozen_lost=[x["ordinal"] for x,y in pairs if x["correct"] and not y["correct"]],
          last_lost=[x["ordinal"] for x,y in pairs if x["last"] and not y["last"]]))
    print(json.dumps(dict(owner=owner.name,reference=PINS[k],profile=k,launch=key,
         manifest=t.q.digest(owner/"candidate.sha256"),proof=score["proof"],tokens=score["tokens"],
         shape_match_AB=rows,trace=trace,added=sum(x["added"] for x in trace),versus_AB=matches,formal=False,lossless=False),sort_keys=True))


def main(action,key,k):
    need(HERE.parent==r.N and HERE.name.startswith("tw196-burst.") and Path.cwd()==r.HOME[k],"scope")
    q.checked(HERE,key)
    s.guard(PIN)
    part=JOB/str(k)/"part-071"
    sp.run([q.PREFIX,"-B","pair186.py",str(JOB),str(k),"71",PINS[k]],cwd=TOOLS,
           stdout=sp.DEVNULL,timeout=90,check=True)
    name=f"tw196-q{k}-"+HERE.name.split(".")[-1].lower()
    with ExitStack() as stack:
        t,data=batch.setup(stack,k,71)
        plan=batch.preview(t,data)
        frozen=q.read(part/"plan.json")
        need(all(plan[field]==frozen[field] for field in plan if field!="plugins")
             and frozen["release"]==PIN and frozen["wheel"]==u.WHEEL,"deployment")
        p,_=entry(t,data,k,Path("/plan/candidate"),1,key)
        need(plan["argv"]==data[2].C.digest(p["argv"]) and plan["environment"]==p["base_env_sha"]
             and plan["generation"]==p["generation"] and len(list(batch.groups(data)))==12,"inputs")
        for obj,attr,fn in [(u,"entry",entry),(u,"tag",lambda _:name),(u,"BUDGET",1040),
                            (s.audit173.ranks173,"workers",s.measure)]:
            stack.enter_context(patch.object(obj,attr,fn))
        if action=="check":
            print(name,int(r.active()))
        elif action=="run":
            u.serve(t,data,k,key)
        else:
            need(action=="audit","action")
            report(t,data,k,key,name,part)


if __name__=="__main__":
    os.umask(0o077)
    act,digest,profile=sys.argv[1:]
    main(act,digest,int(profile))
