"""Transplant only the lease and evidence location, after S194 exits.

No launch until both clocks admit. Reuse identical A for a split pair, retain
the prior rejection and check all sealed comparisons in an isolated reader.
"""
from contextlib import ExitStack
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
NEW=HERE.parent
OLD=NEW.parent/"continuation-48h-20261224T090302Z.xcQBvQAK"
JOB=OLD/"tw180-release.PXYluumt"
TAIL=OLD/"tw194-tail.zBLXxjqe"
sys.path.insert(0,str(JOB))
import release180 as s
from release180 import batch,r,q,need,old,u,series

KEY="be93f09511ec13fb6ae869d53d8f2a46f55dc02768030a856c37fcbbbd34adea"
PREV="23e00023c061fffe6588f106dccf2f6b379832391450746b2b52ad62a088cf0d"
LEASE="50660578925dd7bb0dd57a2175ea005831ff6eeee92d0f7c98d9e822a0563826"
W="606c04862e26ad74fe4a5dcafc68528444df9111f3c06c1afe81cb642b8cee44"
CONFIG="34240923c76e58d80a1bbea5a8675f306dbb34f1b2f7bb7a409469a724b14bcc"
START="2026-12-26T09:03:02+00:00"
STOP="2026-12-28T09:03:02+00:00"
STAGES=[i for i,_ in batch.ranges() if i>=74]


def previous_running():
    ident=q.read(TAIL/"identity.json")
    need((ident["pid"],ident["ticks"],ident["launch"],ident["accepted"])==
         (2980975,725668897,PREV,False),"previous identity")
    path=Path("/proc/2980975")
    try:
        cols=(path/"stat").read_text().rsplit(")",1)[1].split()
        if int(cols[19])!=ident["ticks"] or cols[0] in ("X","Z"):
            return False
        need(path.stat().st_uid==os.getuid() and os.fsencode(TAIL/"tail194.py") in
             (path/"cmdline").read_bytes().split(b"\0"),"prior command")
        return True
    except (FileNotFoundError,ProcessLookupError):
        return False


def bind(stack,pin,k):
    need(HERE.name.startswith("tw195-resume.") and NEW.parent==OLD.parent and r.N==OLD and
         NEW.name=="continuation-48h-20261226T090302Z.78m6y5ZG" and s.HERE==JOB,"layout")
    s.guard(KEY)
    q.checked(TAIL,PREV)
    q.checked(HERE,pin)
    q.checked(NEW,LEASE)
    need(q.read(NEW/"window.json")["previous_window"]==r.W and r.STOP==START and
         q.read(TAIL/"rejected.json")["reason"]=="regression-71-[32]","handoff")
    for obj,attr,value in ((r,"N",NEW),(r,"W",W),(r,"CONFIG",CONFIG),
         (r,"START",START),(r,"STOP",STOP),(r,"CFG",NEW/"YYP_LEASE_CONFIG.json"),
         (batch,"CODE",LEASE),(batch,"tag",s.tag),(old,"BASE",HERE),
         (old,"PROG",[q.PREFIX,"-B",str(HERE/"resume195.py")])):
        stack.enter_context(patch.object(obj,attr,value))
    r.check(LEASE,k)


def child(stack,action,pin,k,i,a):
    need(k in (32,64) and i in STAGES and a in ("A","B"),"arm")
    t,data=batch.setup(stack,k,i)
    plan=batch.preview(t,data)
    candidate,_=s.entry(t,data,k,Path("/plan/candidate"),1,KEY)
    need(plan["argv"]==data[2].C.digest(candidate["argv"]) and plan["environment"]==candidate["base_env_sha"]
         and plan["generation"]==candidate["generation"] and plan["window"]==W and
         candidate["common_window"]==W and not candidate["formal"],"plan")
    plan.update(plugins=candidate["plugin_hashes"],wheel=u.WHEEL,release=KEY,mode="measure")
    if action=="check":
        print(json.dumps(plan,sort_keys=True,allow_nan=False))
        return
    name=s.tag(k,i,a)
    dest=HERE/str(k)/f"part-{i:03d}"
    need(plan==q.read(dest/"plan.json") and not list(OLD.glob(name+".*")),"duplicate or drift")
    for obj,attr,fn in [(u,"entry",s.entry),(u,"tag",lambda _:name),(u,"BUDGET",batch.TIMEOUT),
                        (s.audit173.ranks173,"workers",s.measure)]:
        stack.enter_context(patch.object(obj,attr,fn))
    if action=="run":
        need(r.active()>batch.TIMEOUT+300 and not previous_running() and
             (HERE/"handoff.json").is_file() and (TAIL/"terminal.json").is_file(),"admission")
        owner=t.h.owner_dir()
        need(owner.parent==NEW and owner.name.startswith(name+"."),"MAIN")
        if a=="A":
            with patch.object(series,"collect",batch.collect),patch.object(series,"seconds",lambda _:batch.TIMEOUT):
                series.run(t,a,data)
        else:
            u.serve(t,data,k,KEY)
        return
    need(action=="score","action")
    owner,=NEW.glob(name+".*")
    result=batch.audit(t,data,k,a,owner) if a=="A" else s.audit173.audit(t,data,k,owner,KEY)
    result.update(wheel=u.WHEEL if a=="B" else None,release=KEY)
    q.save(dest/(a+".score.json"),result)
    q.log("scored",owner=owner.name,tokens=result["tokens"],correct=result["correct"])


def verify(pin,action,k,i):
    q.checked(HERE,pin)
    argv=[q.PREFIX,"-B","review195.py",action,str(OLD),str(HERE),str(k),str(i)]
    return json.loads(sp.check_output(argv,cwd=HERE,timeout=900))


def reuse(pin,k,i):
    src=JOB/str(k)/f"part-{i:03d}"
    dst=old.folder(k,i)
    name=s.tag(k,i,"A")
    need(not dst.exists() and not (src/"B.score.json").exists(),"already attempted")
    a=q.read(src/"A.score.json")
    owner,=OLD.glob(name+".*")
    need(a["owner"]==owner.name and q.read(owner/"exit_code")==0,"owner")
    plan=old.prep(pin,k,i,"B")
    earlier=q.read(src/"plan.json")
    need(earlier["window"]==q.read(NEW/"window.json")["previous_window"] and
         dict(earlier,window=W)==plan,"cross-window conditions")
    sp.run([q.PREFIX,"-B",str(JOB/"release180.py"),"recheck",KEY,str(k),str(i),"A"],
           cwd=r.HOME[k],timeout=540,check=True)
    dst.mkdir(mode=0o700)
    q.save(dst/"plan.json",plan)
    for f in ("A.score.json","A.log",owner.name+".evidence"):
        need((src/f).is_file() and not (src/f).is_symlink(),"old score")
        with (dst/f).open("xb") as out:
            out.write((src/f).read_bytes())
    q.log("reuse",owner=owner.name,accepted=False)


def check(pin):
    before=r.clock()
    need(before[1]>0,"window closed")
    for k in (32,64):
        for i in (74,122):
            plan=old.prep(pin,k,i,"A")
            need(plan["spec"]["count"]==(384 if i==74 else 90) and plan["window"]==W,"boundary")
            q.log("checked",profile=k,index=i,count=plan["spec"]["count"])
    q.log("preflight",prior=previous_running(),wait=int(before[0]),remaining=int(before[1]),accepted=False)


def schedule(pin):
    q.log("standby",prior=previous_running(),start=START,stop=STOP,accepted=False)
    while True:
        wait,left=r.clock()
        need(left>0 and not (TAIL/"failure.json").exists(),"expired or prior failure")
        if not previous_running():
            need((TAIL/"terminal.json").is_file(),"missing terminal")
            if wait<=0:
                break
        time.sleep(30 if wait<=60 else min(180,wait))
    q.checked(TAIL,PREV)
    reason=q.read(TAIL/"terminal.json")["reason"]
    need(reason=="remaining-catalog-complete-rejected" or reason.startswith("remaining-budget"),"prior reason")
    report=verify(pin,"handoff",0,0)
    need(not previous_running() and not list(NEW.glob("tw180-q*")),"overlap")
    q.save(HERE/"handoff.json",dict(report,prior_terminal=reason,accepted=False))
    q.log("handoff",**report)
    ready={32:0,64:0}
    for i in STAGES:
        if all(i in report["sealed"][str(k)] for k in ready):
            continue
        if not old.enough(r.active()-2*(batch.TIMEOUT+750+q.HANDOFF),"A"):
            return "remaining-budget"
        for a in "AB":
            for k in (32,64):
                if i in report["sealed"][str(k)]:
                    continue
                q.checked(HERE,pin)
                need(not previous_running() and not (TAIL/"failure.json").exists(),"prior changed")
                if a=="A" and report["partial"].get(str(k))==i:
                    reuse(pin,k,i)
                    continue
                name=s.tag(k,i,a)
                need(not list(OLD.glob(name+".*")),"existing predecessor")
                end=old.arm(pin,k,i,a,ready[k])
                if end is None:
                    return f"remaining-budget-{i}-{k}-{a}"
                ready[k]=end
                if a=="B":
                    passed=old.seal(k,i)
                    evidence=verify(pin,"pair",k,i)
                    need(passed==(not evidence["frozen_lost"]),"grading mismatch")
                    q.save(HERE/f"q{k}-{i:03d}.result.json",evidence)
                    q.log("evidence_only",index=i,profile=k,changed=len(evidence["different_ids"]),
                          lost=evidence["frozen_lost"],accepted=False)
    final=verify(pin,"final",0,0)
    q.save(HERE/"coverage.json",final)
    return "catalog-complete-rejected"


def main(action,pin,*args):
    os.umask(0o077)
    with ExitStack() as stack:
        bind(stack,pin,int(args[0]) if args else 32)
        if args:
            k,i,a=args
            return child(stack,action,pin,int(k),int(i),a)
        if action=="preflight":
            return check(pin)
        need(action=="collect" and r.clock()[1]>11440,"action")
        pid=os.getpid()
        ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19])
        identity=dict(pid=pid,ticks=ticks,launch=pin,prior=PREV,accepted=False,folder=HERE.name)
        q.save(NEW/"tw195-claim.json",identity)
        q.save(HERE/"identity.json",identity)
        try:
            reason=schedule(pin)
        except BaseException as exc:
            q.save(HERE/"failure.json",dict(error=type(exc).__name__,utc=time.time(),accepted=False))
            raise
        q.save(HERE/"terminal.json",dict(reason=reason,utc=time.time(),accepted=False))
        q.log("terminal",reason=reason,accepted=False)


if __name__=="__main__":
    main(*sys.argv[1:])
