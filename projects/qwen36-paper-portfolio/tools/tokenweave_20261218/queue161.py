"""Bounded Q32 continuation after a verified S158 budget stop, on yyp only.

Keep each frozen shard and scoring contract. Limit only the outer TP4 lifetime
using measurements from both deployments of the same shard on Q64. The old
coordinator remains untouched and must be retired before the first admission.
"""
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess as sp
import sys
import time
from unittest.mock import patch

HOME=Path(__file__).resolve().parent
OLD=HOME.parent/"tw158-next.b0pdTqwx"
CODE="f5b91597b438d280aa9846abaa06c6879d7c386966aa176b8ce8a43d21367b76"
IDENTITY=dict(launch=CODE,pid=2526151,ticks=712715707)
sys.path[:0]=[str(Path.cwd()),str(OLD)]
import queue158 as r
from queue158 import q, need
import queue151 as s

def cap(times,original):
    need(len(times)==2 and all(type(t) is int and 0<t<=original for t in times),"invalid reference")
    return min(original,max(1500,math.ceil(max(times)*1.35)+60))

def guard(code):
    need(HOME.name.startswith("tw161-tail.") and q.HERE==r.W==Path.cwd()
         and OLD==r.HOME and s.q is q and q.D==HOME.parent,"scope")
    r.guard(CODE)
    q.verify(HOME,code)
    need(q.read(OLD/"identity.json")==IDENTITY and not (OLD/"failure.json").exists(),"old state")

def done():
    if q.alive(IDENTITY["pid"],IDENTITY["ticks"]):
        return False
    need(q.read(OLD/"terminal.json")["reason"]=="window-or-catalog-limit-review","prior terminal")
    lines=[json.loads(line) for line in (OLD/"queue.log").read_text().splitlines()
           if line.startswith("{") and '"event": "budget"' in line]
    need([v["key"] for v in lines]==["64-15A","32-11A"],"unexpected boundary")
    for folder,i in ((r.Y,14),(r.W,10)):
        r.prior(folder/f"part-{i:03d}")
    need(set(q.read(OLD/"32-10B.json"))=={"ready"},"missing handoff")
    return True

def timings(i,rec):
    need(11<=i<=14 and rec["index"]==i,"scope")
    folder=r.Y/f"part-{i:03d}"
    r.prior(folder)
    spec=rec["plan"]["spec"]
    need(q.read(folder/"plan.json")["plan"]["spec"]==spec and
         spec["task"]==("HumanEval" if i<13 else "MMLU"),"same input and task")
    clocks=[]
    for arm in "AB":
        receipt=q.read(folder/(arm+".score.json"))
        name=receipt["owner"]
        need(receipt["spec"]==spec and name.startswith(q.grade.tag(i,arm)+".")
             and Path(name).name==name,"binding")
        owner=q.R/name
        need(owner.resolve(strict=True)==owner and q.read(owner/"exit_code")==0,"peer terminal")
        a,b=[datetime.fromisoformat((owner/key).read_text().strip())
             for key in ("started_target_clock","ended_target_clock")]
        clocks.append(math.ceil((b-a).total_seconds()))
    return dict(index=i,task=spec["task"],count=spec["count"],past_seconds=clocks,
                ceiling=cap(clocks,rec["seconds"]),old=rec["seconds"],
                receipt=hashlib.sha256((folder/"results.sha256").read_bytes()).hexdigest())

def initial(code):
    guard(code)
    records=s.preflight(r.Q)
    entries=[]
    for i in range(11,15):
        need(records[i]==r.record(i),"catalog")
        entries.append(timings(i,records[i]))
    return entries

def arm_run(code,rec,arm,ready,limit):
    i=rec["index"]
    tag=s.f.tag(i,arm)
    count=2 if arm=="A" else 1
    folder=r.W/f"part-{i:03d}"
    q.log("waiting",tag=tag,earliest=ready,remaining=int(q.left()),ceiling=limit)
    created=False
    while q.wait_for_slot(tag,ready,limit,count):
        guard(code)
        need(done() and r.record(i)==rec and timings(i,rec)["ceiling"]==limit,"identity or budget")
        need(not list(q.R.glob(tag+".*")),"duplicate")
        if not q.enough(q.left(),limit,count):
            return None
        if arm=="A" and not created:
            folder.mkdir(mode=0o700)
            q.save(folder/"plan.json",rec)
            created=True
        need(q.read(folder/"plan.json")==rec and not (folder/(arm+".score.json")).exists()
             and not (folder/"results.sha256").exists(),"receipt already present")
        if arm=="B":
            need((folder/"A.score.json").is_file(),"missing A")
        args=["python3","-B",str(q.ADMIT),"--config",str(q.R/"YYP_LEASE_CONFIG.json"),
              "--wait-seconds","90","tp4",tag,"--","timeout","-k","95s",
              str(limit+170)+"s",*s.PROGRAM,"run",str(i),arm]
        q.log("main",tag=tag,remaining=int(q.left()),ceiling=limit)
        with (folder/(arm+".log")).open("a") as sink:
            proc=sp.run(args,stdout=sink,stderr=sp.STDOUT)
        candidates=list(q.R.glob(tag+".*"))
        if proc.returncode==75 and not candidates:
            time.sleep(10)
            continue
        need(proc.returncode==0 and len(candidates)==1,"MAIN terminal")
        end=time.time()
        q.log("released",owner=candidates[0].name)
        guard(code)
        with patch.object(q,"call",side_effect=r.score_call):
            s.audit(candidates[0],folder,i,arm)
        return end+q.HANDOFF
    return None

def run(code):
    expected=initial(code)
    q.save(HOME/"bounds.json",expected)
    q.log("following",remaining=int(q.left()),prior=IDENTITY["pid"])
    while not done():
        if q.left()<=0:
            return "window-before-prior"
        time.sleep(12)
        guard(code)
    ready=max(q.read(OLD/"terminal.json")["utc"],q.read(OLD/"32-10B.json")["ready"])
    for row in expected:
        i=row["index"]
        rec=r.record(i)
        r.prior(r.W/f"part-{i-1:03d}")
        folder=r.W/f"part-{i:03d}"
        need(not folder.exists() and not folder.is_symlink() and row==timings(i,rec),"unsubmitted")
        for arm in "AB":
            ready=arm_run(code,rec,arm,ready,row["ceiling"])
            if ready is None:
                return f"remaining-budget-{i}-{arm}"
            q.save(HOME/f"32-{i}{arm}.json",dict(ready=ready))
        grades=[q.read(folder/(arm+".score.json")) for arm in "AB"]
        pair=s.f.compare(*grades,i,rec["plan"]["spec"])
        q.save(folder/"compare.json",pair)
        with (folder/"results.sha256").open("x") as dst:
            for path in sorted(folder.iterdir()):
                if path.name!="results.sha256":
                    need(not path.is_symlink() and path.is_file(),"receipt")
                    dst.write(hashlib.sha256(path.read_bytes()).hexdigest()+"  "+path.name+"\n")
        q.log("compared",result=pair)
        if not pair["non_regression"]:
            return f"regression-{i}"
        r.prior(folder)
    return "reference-shards-complete"

if __name__=="__main__":
    os.umask(0o077)
    action,code=sys.argv[1:]
    if action=="preflight":
        q.log("checked",entries=initial(code),remaining=int(q.left()),prior_done=done())
    else:
        need(action=="start","action")
        guard(code)
        ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19])
        q.save(HOME/"identity.json",dict(pid=os.getpid(),ticks=ticks,launch=code))
        try:
            status=run(code)
        except BaseException as exc:
            q.save(HOME/"failure.json",dict(error=type(exc).__name__,utc=time.time()))
            raise
        q.save(HOME/"terminal.json",dict(reason=status,utc=time.time()))
        q.log("terminal",reason=status)
