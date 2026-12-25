"""Collect the remaining frozen MMLU pairs after S180's first rejection.

The release stays rejected. Never restart a service, replace a score, modify
the old controller or use an old identity as the current owner. Only previously
absent result folders under S180 may be added, through the original launcher.
"""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
JOB=HERE.parent/"tw180-release.PXYluumt"
sys.path.insert(0,str(JOB))
import release180 as s
from release180 import batch,r,q,need,old
import queue180

KEY="be93f09511ec13fb6ae869d53d8f2a46f55dc02768030a856c37fcbbbd34adea"
IDENTITY=dict(pid=2666495,ticks=718181062,launch=KEY)
FIRST="3bb1b488c1a58faf9a05f752aad76108486b4b0e7577be94d7dee1d60d6d7ed3"
SOURCE=HERE.parent/"tw189-src.FIQn5SY9"
MAP=HERE.parent/"tw187-quality.hx3qzz23/map32.json"
FUTURE=[i for i,_ in batch.ranges() if i>=74]


def live():
    path=Path("/proc")/str(IDENTITY["pid"])
    try:
        cols=(path/"stat").read_text().rsplit(")",1)[1].split()
        if int(cols[19])!=IDENTITY["ticks"] or cols[0] in ("X","Z"):
            return False
        need(path.stat().st_uid==os.getuid() and os.fsencode(JOB/"queue180.py") in
             (path/"cmdline").read_bytes().split(b"\0"),"controller")
        return True
    except (FileNotFoundError,ProcessLookupError):
        return False


def guard(pin):
    need(HERE.parent==r.N and HERE.name.startswith("tw194-tail.") and Path.cwd()==r.HOME[32],"scope")
    q.checked(HERE,pin)
    s.guard(KEY)
    need(q.read(JOB/"identity.json")==IDENTITY and not (JOB/"failure.json").exists(),"controller")
    q.pin(SOURCE/"source.sha256","392145b7847cde6fb28d444c37e4cc77b2131f321af57d855a91942c7333f7e2")
    sp.run(["sha256sum","--quiet","-c","source.sha256"],cwd=SOURCE,check=True)
    q.pin(MAP,"3c654d4dd93cf6b7e2bec75e33990e80a7b1c47de18dfd482252c9698ca31bb9")
    q.pin(JOB/"32/part-071/results.sha256",FIRST)
    need(q.read(JOB/"32/part-071/compare.json")["frozen"]["lost"]==[9134],"rejection")
    return r.active()


def vacant():
    for k in (32,64):
        for i in FUTURE:
            need(not (JOB/str(k)/f"part-{i:03d}").exists(),"prior output")
            for a in "AB":
                name=s.tag(k,i,a)+".*"
                need(not list(r.N.glob(name)) and not list(q.R.glob(name)),"prior service")


def review(i,k):
    src=("import sys,json;from pathlib import Path;from cohort189 import inspect;"
         "j,m,b=map(Path,sys.argv[1:]);"
         f"print(json.dumps(inspect(j,json.loads(m.read_text()),{k},{i},b)))")
    result=json.loads(sp.check_output([q.PREFIX,"-B","-c",src,str(JOB),str(MAP),
                                      str(HERE/f"q{k}-{i:03d}")],cwd=SOURCE,timeout=240))
    q.log("reviewed",**result)
    return result


def handoff():
    need(not live(),"still running")
    queue180.prefix()
    r.check(batch.CODE,32)
    vacant()
    ready={}
    rejected=[]
    for k in (32,64):
        for i in range(20,72,3):
            part=JOB/str(k)/f"part-{i:03d}"
            sp.run(["sha256sum","--quiet","-c","results.sha256"],cwd=part,check=True)
            a,b=[q.read(part/(arm+".score.json")) for arm in "AB"]
            comp=old.compare(a,b)
            need(comp==q.read(part/"compare.json") and comp["index"]==i and comp["profile"]==k and
                 all(x["release"]==KEY for x in (a,b)) and b["wheel"]==s.u.WHEEL,"prior pair")
            need(i==71 or comp["non_regression"],"earlier rejection")
        if not comp["non_regression"]:
            rejected.append(k)
        review(71,k)
        owner,=r.N.glob(s.tag(k,71,"B")+".*")
        need(b["owner"]==owner.name and q.read(owner/"exit_code")==0,"release")
        ready[k]=datetime.fromisoformat((owner/"ended_target_clock").read_text().strip()).timestamp()+q.HANDOFF+5
    reason=q.read(JOB/"terminal.json")["reason"]
    need(32 in rejected and reason==f"regression-71-{rejected}","unrelated terminal")
    q.save(HERE/"rejected.json",dict(reason=reason,prior=IDENTITY,accepted=False,first=FIRST))
    return ready


def collect(pin):
    q.log("awaiting_terminal",remaining=int(guard(pin)),accepted=False)
    while live() or not (JOB/"terminal.json").is_file():
        if guard(pin)<4*(batch.TIMEOUT+750+q.HANDOFF):
            return "waiting-budget"
        if not live() and not (JOB/"terminal.json").is_file():
            raise RuntimeError("no prior receipt")
        time.sleep(20)
    guard(pin)
    ready=handoff()
    for i in FUTURE:
        if not old.enough(guard(pin)-2*(batch.TIMEOUT+750+q.HANDOFF),"A"):
            return "remaining-budget"
        for a in "AB":
            for k in (32,64):
                guard(pin)
                need(not live() and (HERE/"rejected.json").is_file(),"prior controller")
                end=old.arm(KEY,k,i,a,ready[k])
                if end is None:
                    return f"remaining-budget-{k}-{i}-{a}"
                ready[k]=end
                if a=="B":
                    passed=old.seal(k,i)
                    evidence=review(i,k)
                    need(passed==(not evidence["frozen_lost"]),"grading mismatch")
                    q.log("evidence_only",index=i,profile=k,part_non_regression=passed,accepted=False)
    return "remaining-catalog-complete-rejected"


def main(action,pin):
    os.umask(0o077)
    guard(pin)
    with patch.object(old,"PROG",[q.PREFIX,"-B",str(JOB/"release180.py")]), \
         patch.object(batch,"tag",s.tag),patch.object(old,"BASE",JOB):
        if action=="check":
            vacant()
            r.check(batch.CODE,32)
            for k in (32,64):
                plan=old.prep(KEY,k,74,"A")
                need(plan["wheel"]==s.u.WHEEL and plan["spec"]["first_ordinal"]==9291 and
                     plan["spec"]["count"]==384 and plan["mode"]=="measure","first missing")
            q.log("check",prior_running=live(),remaining=int(guard(pin)),parts=FUTURE,accepted=False)
            return
        need(action=="collect" and guard(pin)>11440,"action")
        pid=os.getpid()
        ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19])
        identity=dict(pid=pid,ticks=ticks,launch=pin,prior=IDENTITY,accepted=False)
        q.save(HERE.parent/"tw194-part074-claim.json",dict(identity,folder=HERE.name))
        q.save(HERE/"identity.json",identity)
        try:
            reason=collect(pin)
        except BaseException as exc:
            q.save(HERE/"failure.json",dict(error=type(exc).__name__,utc=time.time(),accepted=False))
            raise
        q.save(HERE/"terminal.json",dict(reason=reason,utc=time.time(),accepted=False))
        q.log("terminal",reason=reason,accepted=False)


if __name__=="__main__":
    main(*sys.argv[1:])
