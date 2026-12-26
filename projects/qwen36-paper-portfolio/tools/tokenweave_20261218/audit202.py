"""Read the sealed A/B reports and classify free-run variation, without changing any score."""
import itertools
from pathlib import Path
import json
import subprocess as sp
import sys
import time
import os

import order174 as order
import positions176
import queue202 as q
import qualify202
from plan160 import check, digest, read, save

HERE=Path(__file__).resolve().parent
X=HERE.parent/"tw202-pairs.byqoKWRE"
PIN="8f10598920f0bf346cca573f34c2b9045620d8bc29028e54df3954c8d74b9a24"


def classify(streams,keys):
    check(len(streams)==6,"six arms")
    result={"stable_native_changed":[],"variable_native":[],"unseen_candidate":[],
            "stable_both_identical":[],"variable_candidate":[]}
    for key in keys:
        seq=[tuple(s["rows"][key]["ids"]) for s in streams]
        a,b=set(seq[::2]),set(seq[1::2])
        if len(a)>1:
            result["variable_native"].append(key)
        elif a!=b:
            result["stable_native_changed"].append(key)
        else:
            result["stable_both_identical"].append(key)
        if b-a:
            result["unseen_candidate"].append(key)
        if len(b)>1:
            result["variable_candidate"].append(key)
    return result


def compare(k,pin):
    check(HERE.parent.name==qualify202.ROOT and digest(X/"launch.sha256")==PIN,"pair source")
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=X,check=True)
    file=X/f"report{k}.json"
    check(file.resolve()==file and digest(file)==pin,"timing report")
    # Repeat the original independent reader first. Never select a different A or B.
    t=q.score.context(q.D,k)
    t.unified=True
    q.lease.WINDOWS[q.E.name]=(qualify202.probe.WINDOW,qualify202.probe.CFG)
    rows=[(role,q.owner(key)) for p,key in q.schedule() if p==k
          for role in ["native" if key.endswith("-a") else "candidate"]]
    report=q.runner.report(t,q.PLAN,q.Q/f"proof{k}.json",q.PROOFS[k],[r[1] for r in rows])
    check(json.loads(json.dumps(report,allow_nan=False))==read(file) and digest(file)==pin,"recheck")
    items=[s for pair in report["pairs"] for s in pair]
    streams=[order.packets(owner/role,k,item["receipt"]) for (role,owner),item in zip(rows,items,strict=True)]
    names=["A1","B1","A2","B2","A3","B3"]
    pairs={}
    for i,j in itertools.combinations(range(6),2):
        a,b=streams[i],streams[j]
        change=positions176.changes(a,b)
        if i%2==0 and j==i+1:
            check(change["matched"]==report["free_schedule"][i//2]["measured_exact"],"formal difference")
        pairs[names[i]+"-"+names[j]]=dict(exact=change["matched"],
            same_http_rank=sum(x==y for x,y in zip(a["order"],b["order"],strict=True)),
            first_frame_change=change["first_frame_change"],changes=change["changes"])
    return dict(profile=k,timing=pin,comparisons=pairs,
                per_request=classify(streams,t.h.KEYS[2:]),worker_order_proven=False,
                substitute_scores=False)


def watch():
    check(HERE.parent.name==qualify202.ROOT and digest(X/"launch.sha256")==PIN,"scope")
    check(read(X/"identity.json")==read(q.E/"tw202-claim.json"),"identity")
    check(digest(HERE/"launch.sha256")==sys.argv[2],"audit binding")
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=HERE,check=True)
    save(HERE/"identity.json",dict(pid=os.getpid(),launch=sys.argv[2],
         ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19])))
    todo={"32","64","mmlu"}
    end=q.lease.when(read(q.E/"window.json")["utc_stop"])
    while todo and time.time()<end:
        for key in sorted(todo):
            if key=="mmlu":
                ready=(q.Z/"terminal.json").is_file()
                failed=any((j/"failure.json").exists() for j in (q.U,q.Z))
                args=["review200.py",str(q.Z)]
            else:
                file=X/("report"+key+".json")
                ready=file.exists() and file.stat().st_size>0 and time.time()-file.stat().st_mtime>8
                failed=(X/"failure.json").exists() and not ready
                args=["audit202.py",key,digest(file)] if ready else []
            if not (failed or ready):
                continue
            todo.remove(key)
            try:
                check(not failed,"collection failed")
                sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=HERE,check=True)
                raw=sp.check_output([sys.executable,"-B",*args],cwd=HERE,timeout=2400)
                data=json.loads(raw)
                output=HERE/("review-"+key+".json")
                save(output,data)
                print(key,digest(output),flush=True)
            except Exception as exc:
                save(HERE/("failure-"+key+".json"),dict(error=str(exc)[:300]))
        if todo:
            time.sleep(30)
    save(HERE/"closed.json",dict(outstanding=sorted(todo),passed_e2e=False))


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1]=="watch":
        watch()
    else:
        print(json.dumps(compare(int(sys.argv[1]),sys.argv[2]),sort_keys=True,allow_nan=False))
