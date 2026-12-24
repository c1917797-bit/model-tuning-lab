"""Resume the two frozen MMLU catalogs under a separate 48 h MAIN lease on yyp.

Run each arm in a fresh interpreter, from its original deployment directory.
Only the evidence scope and clock change. Historical leases and ledgers remain read-only.
"""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import time
from unittest.mock import patch

N=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
import queue142 as q
from smoke57 import need, pin

CONFIG="302140da5ea354ca583e4d850fea9c845845e26a5ddbc5bacf8ec650899728fb"
W="84e8219db11a5eb2b770e11da89266a96514b332edf1eb4e176170967ca1266c"
START="2026-12-24T09:03:02+00:00"
STOP="2026-12-26T09:03:02+00:00"
HOME={32:q.D/"tw151-q32.5V4GBBzv",64:q.D/"tw142-queue.utN3uESI"}
PINS={32:"e9257e668e707d2adb096bb4669372d0c06c8d8587e93dc52a19b3a60c6bc16d",
      64:"6d0f15b785a5ad8f209ae2ede0b087a5593ec4f3ca7d195583a138c3cc50b1a1"}
CAT={32:"0f547a6bb11baa36d95ea31aa29f95648649ff99edc360b95b52dc4797cecc91",
     64:"72f60740b1e1442003874e95549b5755c1ef264fac9532337962426cd120cca7"}
CFG=N/"YYP_LEASE_CONFIG.json"
PROGRAM=[q.PREFIX,"-B",str(Path(__file__).resolve())]
CONTROL=q.R/".main-state"

def times(lease,utc,boot):
    need(lease["utc_start"]==START and lease["utc_stop"]==STOP and
         172790<lease["boottime_stop_seconds"]-lease["boottime_start_seconds"]<=172800,"period")
    return (max(datetime.fromisoformat(START).timestamp()-utc,lease["boottime_start_seconds"]-boot),
            min(datetime.fromisoformat(STOP).timestamp()-utc,lease["boottime_stop_seconds"]-boot)-180)

def clock():
    lease=json.loads(pin(N/"window.json",W))
    need(lease["physical_npu"]==[2,3,4,5] and lease["logical_npu"]==[0,1,2,3] and
         lease["boot_id"]==q.BOOT==Path("/proc/sys/kernel/random/boot_id").read_text().strip()
         and lease["uid"]==os.getuid() and lease["target"]=="yyp/ma","target")
    return times(lease,time.time(),time.clock_gettime(time.CLOCK_BOOTTIME))

def check(code,k):
    need(N.parent==q.R.parent and q.HERE==Path.cwd()==HOME[k],"scope")
    q.verify(q.HERE,PINS[k])
    q.checked(N,code)
    cfg=json.loads(pin(CFG,CONFIG))
    for role in ("tp4_owner","single_owner","window"):
        ref=cfg[role]
        p=Path(ref["path"])
        need(p.resolve(strict=True)==p and p.parent==N,"owner path")
        pin(p,ref["sha256"])
    need(cfg["window"]["path"]==str(N/"window.json") and cfg["scheduler_state"]==str(CONTROL) and
         cfg["native_group_lock"]=="/home/chicaihong/ascend/.qwen36-npu-2-5.lock","MAIN")
    clock()
    return json.loads(pin(N/str(k)/"catalog.json",CAT[k]))["records"]

def active():
    wait,left=clock()
    need(wait<=0 and left>0,"outside 48h window")
    return left

def bound(bundle):
    t=bundle[0]
    need(t.ctx.scope==q.R,"original scope")
    t.ctx.scope=N
    return bundle

def tag(k,i,a):
    need(k in (32,64) and 14<=i<=122 and a in ("A","B"),"MMLU arm")
    return ("tw151-c" if k==32 else "tw142-s")+f"{i:03d}"+a.lower()

def role(k,i,a,action,rec,folder):
    import serial142 as series
    def rendered(t,data):
        root=folder/("native" if a=="A" else "candidate")
        plan,_=series.entry(t,a,root,10001,data)
        need(plan["common_window"]==W and plan["concurrency"]==1 and
             plan["spec"]==rec["plan"]["spec"] and plan["profiling"] is False,"new lease entry")
        return {"index":i,"arm":a,"binding":W,"plugins":bool(plan["plugin_env"])}
    if action=="run":
        owner=Path(os.environ["QWEN_RUN_EVIDENCE"])
        need(owner.resolve(strict=True)==owner and owner.parent==N and
             owner.name.startswith(tag(k,i,a)+".") and active()>1745,"MAIN owner")
    else:
        need(action in ("check","score"),"action")
    if k==32:
        import full151 as f
        orig=f.setup
        with patch.object(f,"HOME",N/"32"),patch.object(f,"setup",lambda:bound(orig())):
            if action=="check":
                bundle=f.setup()
                t=bundle[0]
                data=f.select(bundle,i)
                with patch.object(series.s,"make",f.deploy.make),patch.object(series.s,"MEASURE",f.deploy.S26),\
                     patch.object(series,"SMOKE",f.SMOKE),patch.object(series,"SCOPE","Q32-S151-frozen-full"):
                    need(f.plan(t,data)==rec["plan"],"plan32")
                    return rendered(t,data)
            if action=="run":
                return f.main("run",i,a)
            owner,=N.glob(tag(k,i,a)+".*")
            return f.main("score",i,a,str(owner))
    original=series.catalog_for
    with patch.object(series,"catalog_for",lambda d:bound(original(d))):
        t,data=series.selected(series.catalog_for(q.D),i)
        need(series.plan(t,data)==rec["plan"],"plan64")
        if action=="check":
            return rendered(t,data)
        if action=="run":
            return series.run(t,a,data)
        owner,=N.glob(tag(k,i,a)+".*")
        _,answers,checks=series.reopen(t,a,owner,data)
        q.save(folder/(a+".json"),dict(arm=a,count=len(checks),tokens=sum(len(y[1]) for y in answers),
               stopped=sum(x["finish_reason"]=="stop" for x in checks),full=False))
        return q.grade.collect(q.D,folder,i,a,owner)

def child(code,k,i,a,action):
    rec=check(code,k)[i]
    need(rec["index"]==i and rec["plan"]["spec"]["task"]=="MMLU","task")
    folder=N/str(k)/f"part-{i:03d}"
    if action!="check":
        need(q.read(folder/"plan.json")==rec,"plan")
    result=role(k,i,a,action,rec,folder)
    if action=="score":
        need(result["owner"].startswith(tag(k,i,a)+".") and
             len(result["scored"])==rec["plan"]["spec"]["count"],"score")
        q.save(folder/(a+".score.json"),result)
        q.log("scored",owner=result["owner"],tokens=result["tokens"],correct=result["correct"])
    elif action=="check":
        need(result["plugins"]==(a=="B"),"role")
        q.log("checked",profile=k,**result)

def previous(k,i):
    p=HOME[k]/f"part-{i:03d}"
    sp.run(["sha256sum","--quiet","-c","results.sha256"],cwd=p,check=True)
    need(q.read(p/"compare.json")["non_regression"],"previous regression")

def first():
    need(not q.alive(2554417,714073832) and not q.alive(2583317,715244298),"old queue live")
    last=q.D/"tw163-last.15MCbwMj"
    tail=q.D/"tw161-tail.Bgk3t8QA"
    need(not (last/"failure.json").exists() and not (tail/"failure.json").exists(),"prior fault")
    previous(64,14)
    previous(32,13)
    need(q.read(tail/"terminal.json")["reason"] in ("remaining-budget-14-A","reference-shards-complete"),"prior stop")
    i=14
    if (HOME[32]/"part-014").exists():
        previous(32,14)
        i=15
    for k,j in ((64,15),(32,i)):
        need(not (HOME[k]/f"part-{j:03d}").exists() and
             not list(q.R.glob(tag(k,j,"A")+".*")),"unresolved original")
    return {32:i,64:15}

def invoke(code,k,i,a,action):
    return [*PROGRAM,action,code,str(k),str(i),a]

def enough(left,limit,a):
    # Start a pair only if both arms plus all cleanup and handoff reserves fit.
    return left>max(1800,(limit+700+q.HANDOFF)*(2 if a=="A" else 1))

def arm(code,k,i,a,rec,ready):
    name=tag(k,i,a)
    folder=N/str(k)/f"part-{i:03d}"
    limit=rec["seconds"]
    q.log("waiting",tag=name,remaining=int(active()),ready=ready)
    while enough(active(),limit,a):
        if time.time()<ready or (CONTROL/"tp4.json").exists():
            time.sleep(8)
            continue
        need(not list(N.glob(name+".*")) and not list(q.R.glob(name+".*")),"duplicate")
        need(shutil.disk_usage(N).free>10*1024**3,"evidence space")
        info=sp.check_output(["npu-smi","info"],text=True,timeout=20)
        if sorted(re.findall(r"No running processes found in NPU ([2345])\s",info))!=list("2345"):
            time.sleep(8)
            continue
        sp.run(invoke(code,k,i,a,"check"),cwd=HOME[k],check=True,timeout=240)
        if not enough(active(),limit,a):
            return None
        if a=="A" and not folder.exists():
            folder.mkdir(mode=0o700)
            q.save(folder/"plan.json",rec)
        need(q.read(folder/"plan.json")==rec and not (folder/(a+".score.json")).exists() and
             not (folder/"results.sha256").exists() and (a=="A" or (folder/"A.score.json").is_file()),"state")
        cmd=["python3","-B",str(q.ADMIT),"--config",str(CFG),"--wait-seconds","90",
             "tp4",name,"--","timeout","-k","95s",str(limit+170)+"s",*invoke(code,k,i,a,"run")]
        q.log("main",tag=name,remaining=int(active()))
        with (folder/(a+".log")).open("a") as sink:
            proc=sp.run(cmd,cwd=HOME[k],stdout=sink,stderr=sp.STDOUT)
        candidates=list(N.glob(name+".*"))
        if proc.returncode==75 and not candidates:
            time.sleep(10)
            continue
        need(proc.returncode==0 and len(candidates)==1,"MAIN terminal")
        break
    else:
        return None
    end=time.time()
    owner=candidates[0]
    need(owner.resolve(strict=True)==owner and q.read(owner/"exit_code")==0,"owner")
    q.log("released",owner=owner.name)
    sp.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=owner,check=True)
    with (folder/(owner.name+".evidence")).open("x") as out:
        for path in sorted(owner.rglob("*")):
            need(not path.is_symlink(),"owner symlink")
            if path.is_file():
                out.write(hashlib.sha256(path.read_bytes()).hexdigest()+"  ./"+str(path.relative_to(owner))+"\n")
    sp.run(invoke(code,k,i,a,"score"),cwd=HOME[k],check=True,timeout=600)
    return end+q.HANDOFF

def seal(k,i,rec):
    folder=N/str(k)/f"part-{i:03d}"
    grades=[q.read(folder/(a+".score.json")) for a in "AB"]
    if k==32:
        import full151
        compare=full151.compare
    else:
        compare=q.grade.compare
    pair=compare(*grades,i,rec["plan"]["spec"])
    q.save(folder/"compare.json",pair)
    with (folder/"results.sha256").open("x") as out:
        for p in sorted(folder.iterdir()):
            if p.name!="results.sha256":
                need(p.is_file() and not p.is_symlink(),"receipt")
                out.write(hashlib.sha256(p.read_bytes()).hexdigest()+"  "+p.name+"\n")
    q.log("paired",profile=k,index=i,comparison=pair)
    return pair["non_regression"]

def schedule(code):
    while True:
        wait,left=clock()
        if wait<=0:
            break
        time.sleep(min(wait,30))
    start=first()
    records={k:json.loads(pin(N/str(k)/"catalog.json",CAT[k]))["records"] for k in HOME}
    ready={k:0 for k in HOME}
    # Complete both B arms before spending the budget on another A.
    stopped=set()
    for j in range(123-min(start.values())):
        todo=[]
        for k in (32,64):
            i=start[k]+j
            if i>=123 or k in stopped:
                continue
            rec=records[k][i]
            reserved=sum(old["seconds"]+700+q.HANDOFF for _,_,old in todo)
            if not enough(active()-reserved,rec["seconds"],"A"):
                stopped.add(k)
                continue
            nxt=arm(code,k,i,"A",rec,ready[k])
            if nxt is not None:
                ready[k]=nxt
                todo.append((k,i,rec))
            else:
                stopped.add(k)
        if not todo:
            return "budget"
        for k,i,rec in todo:
            nxt=arm(code,k,i,"B",rec,ready[k])
            if nxt is None:
                return f"budget-before-{k}-{i}-B"
            ready[k]=nxt
            if not seal(k,i,rec):
                return f"regression-{k}-{i}"
    return "budget" if stopped else "catalog-complete"

if __name__=="__main__":
    os.umask(0o077)
    act,code,*extra=sys.argv[1:]
    if act=="start":
        check(code,32)
        ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19])
        q.save(N/"identity.json",dict(pid=os.getpid(),ticks=ticks,launch=code))
        try:
            q.log("armed",wait=clock()[0],utc_start=START,utc_stop=STOP)
            reason=schedule(code)
        except BaseException as exc:
            q.save(N/"failure.json",dict(error=type(exc).__name__,utc=time.time()))
            raise
        q.save(N/"terminal.json",dict(reason=reason,utc=time.time()))
        q.log("terminal",reason=reason)
    else:
        k,i,side=extra
        child(code,int(k),int(i),side,act)
