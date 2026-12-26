"""Fill the missing 896 *measure* rows per 0.2.0 deployment. Never relaunch A."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
MAIN=HERE.parent/"tw195-resume.4gXHL2fW"
sys.path.insert(0,str(MAIN))
import resume195 as host
from resume195 import q,r,old,s,batch,u,need

PREV="f6b5758e8d1f7819f2dcbbd80ecdde55df389afb50abfc9f013b8e5b10d0b434"
HIST=host.OLD/"tw170-batch.8gufva77"
PINS={
    (32,13):"76171fdc026b7a0917f46e2993d93d1685cabe863a0439a7ba1aa32aba9ff470",
    (32,14):"aa2e8724299761992d1db44db1f8e41a67f6c510445dfed597f94fae911477c4",
    (32,17):"5e1f9cfa5aec64a134718f1931df949bee68b06fa651e3ed315837b5ae2c4e72",
    (64,13):"ea3c57e11391c95031e00d66a928e7fd6fbdeb660bcad36eceef93e96755fc77",
    (64,14):"da3b9cbc4bf4b851bae5d559001a383cc6a0d1a3d30606b41fef6317a893bf17",
    (64,17):"e0925f0bb47fde70f6eb7fbdf134e937f2cc90e05c0176a7fd80c64258a31f4d",
}


def tag(k,i,a):
    need((k,i) in PINS and a=="B","only missing B")
    return f"tw200-q{k}-{i:03d}b"


def prior(k,i):
    p=HIST/str(k)/f"part-{i:03d}"
    q.pin(p/"results.sha256",PINS[k,i])
    sp.run(["sha256sum","--quiet","-c","results.sha256"],cwd=p,check=True)
    ref=q.read(p/"A.score.json")
    owner=host.OLD/ref["owner"]
    need(owner.name.startswith(f"tw170-q{k}-{i:03d}a.") and ref["arm"]=="A" and
         ref["profile"]==k and ref["index"]==i and not ref["proof"] and
         not q.read(owner/"exit_code"),"native")
    q.pin(owner/"native/ENTRY_PLAN.json",ref["entry"])
    return p,ref


def clean_end():
    state=q.read(MAIN/"terminal.json")
    need(state["reason"]=="catalog-complete-rejected" and not state["accepted"]
         and not (MAIN/"failure.json").exists(),"preceding queue unresolved")
    data=q.read(MAIN/"coverage.json")
    need([(v["profile"],v["covered"],[j["count"] for j in v["builds"]]) for v in data["profiles"]]
         ==[(32,14042,[896,13146]),(64,14042,[896,13146])] and not data["accepted"]
         and 9134 in data["profiles"][0]["builds"][1]["frozen"]["lost"],"coverage")
    return batch.sha256((MAIN/"coverage.json").read_bytes()).hexdigest()


def child(stack,action,pin,k,i):
    src,ref=prior(k,i)
    t,data=batch.setup(stack,k,i)
    trial=batch.preview(t,data)
    record,_=s.entry(t,data,k,Path("/plan/candidate"),1,host.KEY)
    frozen=q.read(src/"plan.json")
    need(dict(frozen,window=host.W)==trial and frozen["window"]==q.read(host.NEW/"window.json")["previous_window"]
         and ref["spec"]==trial["spec"] and trial["argv"]==data[2].C.digest(record["argv"])
         and trial["environment"]==record["base_env_sha"] and trial["generation"]==record["generation"]
         and record["common_window"]==host.W and record["plugin_env"]["Q38_WEAVE_MODE"]=="measure"
         and record["wheel"]==u.WHEEL and not record["formal"],"protocol")
    trial.update(plugins=record["plugin_hashes"],wheel=u.WHEEL,release=host.KEY,
                 mode="measure",baseline=PINS[k,i],supplement=pin)
    if action=="check":
        print(json.dumps(trial,sort_keys=True,allow_nan=False))
        return
    clean_end()
    p=old.folder(k,i)
    need(trial==q.read(p/"plan.json") and q.read(p/"A.score.json")==ref,"locked")
    name=tag(k,i,"B")
    for obj,attr,fn in [(u,"entry",s.entry),(u,"tag",lambda _:name),(u,"BUDGET",batch.TIMEOUT),
                        (s.audit173.ranks173,"workers",s.measure)]:
        stack.enter_context(patch.object(obj,attr,fn))
    if action=="run":
        owner=t.h.owner_dir()
        need(owner.parent==host.NEW and owner.name.startswith(name+".") and
             r.active()>batch.TIMEOUT+300 and not (p/"B.score.json").exists(),"MAIN")
        u.serve(t,data,k,host.KEY)
        return
    need(action=="score","action")
    owner,=host.NEW.glob(name+".*")
    result=s.audit173.audit(t,data,k,owner,host.KEY)
    result.update(wheel=u.WHEEL,release=host.KEY)
    q.save(p/"B.score.json",result)
    q.log("scored",owner=owner.name,tokens=result["tokens"],correct=result["correct"])


def active():
    ident=q.read(MAIN/"identity.json")
    need((ident["pid"],ident["ticks"],ident["launch"])==(3005642,726136814,PREV),"handoff")
    try:
        cols=Path("/proc/3005642/stat").read_text().rsplit(")",1)[1].split()
        return int(cols[19])==ident["ticks"] and cols[0] not in ("X","Z")
    except FileNotFoundError:
        return False


def prepare(pin,k,i):
    src,ref=prior(k,i)
    plan=old.prep(pin,k,i,"B")
    owner=host.OLD/ref["owner"]
    sp.run(["sha256sum","--quiet","-c",str(src/(owner.name+".evidence"))],cwd=owner,check=True)
    dest=old.folder(k,i)
    dest.mkdir(mode=0o700)
    q.save(dest/"plan.json",plan)
    for name in ("A.log","A.score.json",owner.name+".evidence"):
        with (dest/name).open("xb") as f:
            f.write((src/name).read_bytes())
    q.log("reuse",owner=owner.name,index=i,profile=k,accepted=False)


def schedule(pin):
    q.log("standby",accepted=False,previous=active(),until=host.STOP)
    while active():
        need(not (MAIN/"failure.json").exists(),"predecessor failed")
        if not old.enough(r.active(),"B"):
            return "budget"
        time.sleep(20)
    parent=clean_end()
    need(not list(host.NEW.glob("tw200-q*")),"duplicate")
    q.log("handoff",coverage=parent,accepted=False)
    next_ok=0
    for i in (13,14,17):
        for k in (32,64):
            need(not active() and clean_end()==parent,"prior")
            if not old.enough(r.active(),"B"):
                return "budget"
            prepare(pin,k,i)
            end=old.arm(pin,k,i,"B",next_ok)
            if end is None:
                return "budget"
            old.seal(k,i)
            next_ok=end
    return "supplement-collected-review-required"


def main(act,pin,*args):
    os.umask(0o077)
    need(HERE.name.startswith("tw200-fill.") and MAIN.parent==host.NEW,"scope")
    q.checked(HERE,pin)
    with ExitStack() as stack:
        host.bind(stack,PREV,int(args[0]) if args else 32)
        for obj,attr,value in ((batch,"tag",tag),(old,"BASE",HERE),
                  (old,"PROG",[q.PREFIX,"-B",str(HERE/"fill200.py")])):
            stack.enter_context(patch.object(obj,attr,value))
        if args:
            k,i,a=args
            need(a=="B" and (int(k),int(i)) in PINS,"only missing candidate")
            return child(stack,act,pin,int(k),int(i))
        if act=="preflight":
            for k,i in PINS:
                plan=old.prep(pin,k,i,"B")
                need(plan["spec"]["count"]==(128 if i==13 else 384),"count")
                q.log("plan",profile=k,index=i,sha=batch.sha256(
                    json.dumps(plan,sort_keys=True).encode()).hexdigest())
            return
        if act=="check-native":
            for k,i in PINS:
                src,ref=prior(k,i)
                owner=host.OLD/ref["owner"]
                sp.run(["sha256sum","--quiet","-c",str(src/(owner.name+".evidence"))],cwd=owner,check=True)
                q.log("verified",native=owner.name,accepted=False)
            return
        need(act=="collect" and r.active()>7200 and active() and not (MAIN/"failure.json").exists(),"collect")
        ident=dict(pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
                   folder=HERE.name,launch=pin,prior=PREV,accepted=False)
        q.save(host.NEW/"tw200-claim.json",ident)
        q.save(HERE/"identity.json",ident)
        try:
            reason=schedule(pin)
        except BaseException as e:
            q.save(HERE/"failure.json",dict(error=type(e).__name__,utc=time.time(),accepted=False))
            raise
        q.save(HERE/"terminal.json",dict(reason=reason,utc=time.time(),accepted=False))
        q.log("terminal",reason=reason,accepted=False)


if __name__=="__main__":
    main(*sys.argv[1:])
