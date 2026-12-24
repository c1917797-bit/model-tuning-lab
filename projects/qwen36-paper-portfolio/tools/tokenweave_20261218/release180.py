"""Resume the sealed MMLU catalog on one unified wheel. Do not mix version scores."""
from contextlib import ExitStack
from pathlib import Path
import json
import os
import subprocess as sp
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
PILOT=HERE.parent/"tw173-pilot.QG4MlHzL"
PILOT_KEY="806b443f1b47a3cdef64b35649f4025adfc669907e0af9e6b9c76d88a4518929"
sys.path.insert(0,str(PILOT))
import unified173 as u
from unified173 import batch,r,q,need,series
import queue170 as old
import audit173

base_entry=u.entry
base_workers=audit173.ranks173.workers


def guard(key):
    need(HERE.parent==r.N and HERE.name.startswith("tw180-release.") and
         u.HERE==PILOT and batch.BASE==u.BASE,"layout")
    q.checked(HERE,key)
    q.checked(PILOT,PILOT_KEY)
    batch.guard(u.KEY)
    snap=q.read(HERE/"snapshot.json")
    need(snap["old"]==q.read(u.BASE/"identity.json") and snap["state"]=="T"
         and snap["waiting"]["tag"]=="tw170-q32-020a" and not snap["children"],"handoff")
    proc=Path("/proc")/str(snap["old"]["pid"])
    if proc.exists():
        stat=(proc/"stat").read_text().rsplit(")",1)[1].split()
        need(int(stat[19])!=snap["old"]["ticks"] or stat[0] in ("T","Z"),"legacy controller")
    need(not list(r.N.glob("tw170-q*-0[2-9]*")) and not list(r.N.glob("tw170-q*-1*")),"legacy overlap")


def tag(k,i,a):
    need(k in (32,64) and i>=20 and i in dict(batch.ranges()) and a in ("A","B"),"range")
    return f"tw180-q{k}-{i:03d}"+a.lower()


def entry(t,data,k,root,port,key):
    plan,env=base_entry(t,data,k,root,port,key)
    plan["plugin_env"]["Q38_WEAVE_MODE"]=env["Q38_WEAVE_MODE"]="measure"
    plan.update(stage="S180-unified-MMLU",reference=batch.RULE,diagnostic_only=False,
                batch_index=data[-1],family="q38_weave-0.2.0")
    return plan,env


def measure(*args):
    return base_workers(*args,mode="measure")


def execute(key,k,i,a,action):
    guard(key)
    name=tag(k,i,a)
    with ExitStack() as stack:
        t,data=batch.setup(stack,k,i)
        plan=batch.preview(t,data)
        candidate,_=entry(t,data,k,Path("/plan/candidate"),1,key)
        need(plan["argv"]==data[2].C.digest(candidate["argv"]) and
             plan["environment"]==candidate["base_env_sha"] and
             plan["generation"]==candidate["generation"],"native drift")
        plan.update(plugins=candidate["plugin_hashes"],wheel=u.WHEEL,release=key,mode="measure")
        if action=="check":
            print(json.dumps(plan,sort_keys=True,allow_nan=False))
            return
        dest=HERE/str(k)/f"part-{i:03d}"
        need(plan==q.read(dest/"plan.json"),"plan drift")
        for obj,attr,fn in [(batch,"tag",tag),(u,"entry",entry),(u,"tag",lambda _:name),
                            (u,"BUDGET",batch.TIMEOUT),(audit173.ranks173,"workers",measure)]:
            stack.enter_context(patch.object(obj,attr,fn))
        if action=="run":
            owner=t.h.owner_dir()
            need(owner.parent==r.N and owner.name.startswith(name+".") and
                 r.active()>batch.TIMEOUT+300,"MAIN")
            if a=="A":
                with patch.object(series,"collect",batch.collect),patch.object(
                        series,"seconds",lambda _:batch.TIMEOUT):
                    series.run(t,a,data)
            else:
                u.serve(t,data,k,key)
            return
        need(action in ("score","recheck"),"action")
        owner,=r.N.glob(name+".*")
        output=(batch.audit(t,data,k,a,owner) if a=="A" else audit173.audit(t,data,k,owner,key))
        output.update(wheel=u.WHEEL if a=="B" else None,release=key)
        score=dest/(a+".score.json")
        if action=="recheck":
            need(output==q.read(score),"replay")
        else:
            q.save(score,output)
        q.log("scored",owner=owner.name,tokens=output["tokens"],correct=output["correct"])


if __name__=="__main__":
    os.umask(0o077)
    act,key,k,i,a=sys.argv[1:]
    execute(key,int(k),int(i),a,act)
