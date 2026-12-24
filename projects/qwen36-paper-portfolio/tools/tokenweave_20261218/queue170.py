"""Run one native or plugin service at a time through the existing MAIN scheduler."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import time

import batch170 as batch
from batch170 import q,r,BASE,need
import handoff170

PROG=[q.PREFIX,"-B",str(BASE/"batch170.py")]


def compare(a,b):
    need(a["arm"]=="A" and b["arm"]=="B" and not a["proof"] and
         len(set(b["proof"]["pids"]))==4 and a["owner"]!=b["owner"],"arm")
    need(all(a[k]==b[k] for k in ("spec","profile","index","packets","concurrency")),"plan")
    start=a["spec"]["first_ordinal"]
    n=a["spec"]["count"]
    for x in (a,b):
        need([v["ordinal"] for v in x["scored"]]==list(range(start,start+n)) and
             x["correct"]==sum(v["correct"] for v in x["scored"]) and
             x["tokens"]==sum(v["length"] for v in x["scored"]) and x["concurrency"]==batch.WIDTH
             and x["packets"]==(n+batch.WIDTH-1)//batch.WIDTH,"rows")
    rows=list(zip(a["scored"],b["scored"],strict=True))
    def diff(key):
        return [v["ordinal"] for v,w in rows if v[key]!=w[key]]
    def delta(key):
        p,z=[sum(y[key] is True for y in x["scored"]) for x in (a,b)]
        lost=[v["ordinal"] for v,w in rows if v[key] and not w[key]]
        won=[v["ordinal"] for v,w in rows if not v[key] and w[key]]
        missing=[sum(y["missing"] if key=="correct" else y[key] is None for y in x["scored"])
                 for x in (a,b)]
        return dict(correct=[p,z],lost=lost,won=won,missing=missing,loss_pp=100*(p-z)/n,
                    relative_loss_pct=100*(p-z)/p if p else None)
    frozen=delta("correct")
    return dict(count=n,profile=a["profile"],index=a["index"],frozen=frozen,
                auxiliary=delta("last"),different_ids=diff("ids"),different_text=diff("text"),
                different_finish=diff("finish"),tokens=[a["tokens"],b["tokens"]],
                truncations=[sum(v["finish"]=="length" for v in x["scored"]) for x in (a,b)],
                non_regression=not frozen["lost"] and frozen["loss_pp"]<=0,
                mixed_events=b["proof"]["mixed_events"],direct=b["proof"]["direct_calls"],
                formal_timing=False,full=False,lossless=False)


def prep(key,k,i,a):
    command=[*PROG,"check",key,str(k),str(i),a]
    return json.loads(sp.check_output(command,cwd=r.HOME[k],timeout=150))


def folder(k,i):
    return BASE/str(k)/f"part-{i:03d}"


def enough(left,a):
    return left>(batch.TIMEOUT+750+q.HANDOFF)*(2 if a=="A" else 1)


def arm(key,k,i,a,ready):
    p=folder(k,i)
    name=batch.tag(k,i,a)
    plan=prep(key,k,i,a)
    q.log("waiting",tag=name,remaining=int(r.active()),after=ready)
    while enough(r.active(),a):
        if time.time()<ready or (r.CONTROL/"tp4.json").exists():
            time.sleep(5)
            continue
        need(not list(r.N.glob(name+".*")) and not list(q.R.glob(name+".*")),"duplicate")
        need(shutil.disk_usage(BASE).free>10*1024**3,"space")
        info=sp.check_output(["npu-smi","info"],text=True,timeout=20)
        if sorted(re.findall(r"No running processes found in NPU ([2345])\s",info))!=list("2345"):
            time.sleep(5)
            continue
        if a=="A" and not p.exists():
            p.mkdir(mode=0o700)
            q.save(p/"plan.json",plan)
        need(p.resolve(strict=True)==p and q.read(p/"plan.json")==plan
             and not (p/"results.sha256").exists() and not (p/(a+".score.json")).exists()
             and (a=="A" or (p/"A.score.json").is_file()),"state")
        cmd=["python3","-B",str(q.ADMIT),"--config",str(r.CFG),"--wait-seconds","90",
             "tp4",name,"--","timeout","-k","95s",str(batch.TIMEOUT+170)+"s",
             *PROG,"run",key,str(k),str(i),a]
        q.log("main",tag=name,remaining=int(r.active()))
        with (p/(a+".log")).open("a") as sink:
            proc=sp.run(cmd,cwd=r.HOME[k],stdout=sink,stderr=sp.STDOUT)
        matches=list(r.N.glob(name+".*"))
        if proc.returncode==75 and not matches:
            time.sleep(10)
            continue
        need(proc.returncode==0 and len(matches)==1,"MAIN terminal")
        break
    else:
        return None
    end=time.time()
    owner,=matches
    need(owner.resolve(strict=True)==owner and q.read(owner/"exit_code")==0,"owner")
    q.log("released",owner=owner.name)
    sp.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=owner,check=True)
    with (p/(owner.name+".evidence")).open("x") as out:
        for path in sorted(owner.rglob("*")):
            need(not path.is_symlink(),"owner symlink")
            if path.is_file():
                out.write(batch.sha256(path.read_bytes()).hexdigest()+"  ./"+str(path.relative_to(owner))+"\n")
    sp.run([*PROG,"score",key,str(k),str(i),a],cwd=r.HOME[k],check=True,timeout=500)
    return end+q.HANDOFF


def seal(k,i):
    p=folder(k,i)
    comparison=compare(*[q.read(p/(a+".score.json")) for a in "AB"])
    q.save(p/"compare.json",comparison)
    with (p/"results.sha256").open("x") as out:
        for f in sorted(p.iterdir()):
            if f.name!="results.sha256":
                need(f.is_file() and not f.is_symlink(),"receipt")
                out.write(batch.sha256(f.read_bytes()).hexdigest()+"  "+f.name+"\n")
    q.log("paired",profile=k,index=i,correct=comparison["frozen"]["correct"],
          changed=len(comparison["different_ids"]),lost=len(comparison["frozen"]["lost"]))
    return comparison["non_regression"]


def schedule(key):
    # The renewed lease remains authoritative even if the user's time target is later.
    batch.guard(key)
    r.check(batch.CODE,32)
    need(r.active()>7200 and not list(r.N.glob("tw170-q*")),"new run")
    handoff170.drain(BASE)
    ready={}
    for k in (32,64):
        old,=r.N.glob(r.tag(k,16,"B")+".*")
        import datetime
        ready[k]=datetime.datetime.fromisoformat((old/"ended_target_clock").read_text().strip()).timestamp()+q.HANDOFF+5
    for i,stop in batch.ranges():
        if not enough(r.active()-2*(batch.TIMEOUT+750+q.HANDOFF),"A"):
            return "remaining-budget"
        regress=[]
        for a in "AB":
            for k in (32,64):
                nxt=arm(key,k,i,a,ready[k])
                if nxt is None:
                    return f"remaining-budget-{k}-{i}-{a}"
                ready[k]=nxt
                if a=="B" and not seal(k,i):
                    regress.append(k)
        if regress:
            return f"regression-{i}-{regress}"
    return "catalog-complete"


if __name__=="__main__":
    os.umask(0o077)
    key=sys.argv[1]
    batch.guard(key)
    ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19])
    q.save(BASE/"identity.json",dict(pid=os.getpid(),ticks=ticks,launch=key))
    try:
        reason=schedule(key)
    except BaseException as exc:
        q.save(BASE/"failure.json",dict(error=type(exc).__name__,utc=time.time()))
        raise
    q.save(BASE/"terminal.json",dict(reason=reason,utc=time.time()))
    q.log("terminal",reason=reason)
