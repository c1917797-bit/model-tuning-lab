"""One optional, paired Q32 MMLU shard after S161 stops on budget.

No changes to MAIN, prior controllers, runners, grading or the lease. The
310 s between owners includes the first arm's offline scoring time.
"""
import hashlib
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import time

HERE=Path(__file__).resolve().parent
TAIL=HERE.parent/"tw161-tail.Bgk3t8QA"
sys.path[:0]=[str(Path.cwd()),str(TAIL)]
import queue161 as t
from queue161 import q, r, s, need

PREV=dict(launch="c0375f47afac9012d448759380a506a4dea66d4e53e11690ba69ef4c6e0c289a",
          pid=2554417,ticks=714073832)
FOLDER=r.W/"part-014"
# q.left already subtracts 180. h.owner_dir requires strictly more than
# 1890 at launch. Reserve 35 more for MAIN (10 s wait) and process setup.
MIN_B=1890-180+35
LIMIT=1070
MIN_A=MIN_B+LIMIT+q.HANDOFF+35
REFERENCE="d9246157026cd59336c348afe09042db024bab18256452f9d78275c9ad23ddb4"

def enough(seconds,arm):
    need(arm in ("A","B"),"arm")
    return seconds>(MIN_A if arm=="A" else MIN_B)

def guard(pin):
    need(t.HOME==TAIL and q.HERE==Path.cwd()==r.W and HERE.name.startswith("tw163-last.")
         and HERE.parent==q.D and q.HANDOFF==310,"scope")
    t.guard(PREV["launch"])
    q.verify(HERE,pin)
    need(q.read(TAIL/"identity.json")==PREV and not (TAIL/"failure.json").exists(),"predecessor")
    rec=r.record(14)
    match=t.timings(14,rec)
    need(match["receipt"]==REFERENCE and match["past_seconds"]==[970,968]
         and match["count"]==128 and match["task"]=="MMLU","reference")
    return rec

def boundary():
    if q.alive(PREV["pid"],PREV["ticks"]):
        return None
    need(q.read(TAIL/"terminal.json")["reason"]=="remaining-budget-14-A","prior outcome")
    r.prior(r.W/"part-013")
    need(t.done(),"other predecessor")
    return q.read(TAIL/"32-13B.json")["ready"]

def submit(pin,rec,arm,ready):
    name=s.f.tag(14,arm)
    q.log("waiting",tag=name,remaining=int(q.left()),earliest=ready)
    while enough(q.left(),arm):
        if time.time()>=ready and not (q.R/".main-state/tp4.json").exists():
            info=sp.check_output(["npu-smi","info"],text=True,timeout=20)
            if sorted(re.findall(r"No running processes found in NPU ([2345])\s",info))==list("2345"):
                break
        time.sleep(2)
    if not enough(q.left(),arm):
        return None
    need(guard(pin)==rec and boundary()<=ready and not list(q.R.glob(name+".*")),"identity")
    if not enough(q.left(),arm):
        return None
    if arm=="A":
        FOLDER.mkdir(mode=0o700)
        q.save(FOLDER/"plan.json",rec)
    else:
        need(q.read(FOLDER/"plan.json")==rec and (FOLDER/"A.score.json").is_file()
             and not (FOLDER/"B.score.json").exists() and not FOLDER.is_symlink(),"A handoff")
    args=["python3","-B",str(q.ADMIT),"--config",str(q.R/"YYP_LEASE_CONFIG.json"),
          "--wait-seconds","10","tp4",name,"--","timeout","-k","95s",
          str(LIMIT)+"s",*s.PROGRAM,"run","14",arm]
    with (FOLDER/(arm+".log")).open("x") as sink:
        need(enough(q.left(),arm),"clock")
        q.log("main",tag=name,remaining=int(q.left()))
        proc=sp.run(args,stdout=sink,stderr=sp.STDOUT)
    end=time.time()
    matches=list(q.R.glob(name+".*"))
    need(proc.returncode==0 and len(matches)==1,"MAIN terminal")
    owner,=matches
    q.log("released",owner=owner.name)
    need(guard(pin)==rec,"record drift")
    s.audit(owner,FOLDER,14,arm)
    return end+q.HANDOFF

def run(pin):
    rec=guard(pin)
    need(not FOLDER.exists() and not FOLDER.is_symlink(),"duplicate")
    ready=boundary()
    need(ready is not None,"prior still active")
    for arm in "AB":
        ready=submit(pin,rec,arm,ready)
        if ready is None:
            return "budget-before-"+arm
        q.save(HERE/("32-14"+arm+".json"),dict(ready=ready))
    values=[q.read(FOLDER/(a+".score.json")) for a in "AB"]
    pair=s.f.compare(*values,14,rec["plan"]["spec"])
    q.save(FOLDER/"compare.json",pair)
    with (FOLDER/"results.sha256").open("x") as out:
        for path in sorted(FOLDER.iterdir()):
            if path.name!="results.sha256":
                need(path.is_file() and not path.is_symlink(),"file")
                out.write(hashlib.sha256(path.read_bytes()).hexdigest()+"  "+path.name+"\n")
    q.log("compared",result=pair)
    if not pair["non_regression"]:
        return "regression"
    r.prior(FOLDER)
    return "paired"

if __name__=="__main__":
    os.umask(0o077)
    action,pin=sys.argv[1:]
    guard(pin)
    ready=boundary()
    if action=="preflight":
        q.log("checked",ready=ready,remaining=int(q.left()),minimum=[MIN_A,MIN_B])
    else:
        need(action=="start" and ready is not None and enough(q.left(), "A"),"not ready")
        ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19])
        q.save(HERE/"identity.json",dict(pid=os.getpid(),ticks=ticks,launch=pin))
        try:
            status=run(pin)
        except BaseException as exc:
            q.save(HERE/"failure.json",dict(error=type(exc).__name__,utc=time.time()))
            raise
        q.save(HERE/"terminal.json",dict(reason=status,utc=time.time()))
        q.log("terminal",reason=status)
