"""Resume the exact outstanding arms under MAIN without changing any prior controller.
Each subprocess imports the original runner from its own deployment directory.
"""
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import subprocess as sp
import sys, os, time, json

HOME=Path(__file__).resolve().parent
D=HOME.parent
Y=D/"tw142-queue.utN3uESI"
W=D/"tw151-q32.5V4GBBzv"
B5=D/"tw158-b5.EWGGViB5"
CHECK=D/"tw158-check.IWtS8JBV"
HE=D/"tw158-he.brOsyfYa"
sys.path.insert(0,str(Path.cwd()))
import queue142 as q
from smoke57 import need, pin
P="6d0f15b785a5ad8f209ae2ede0b087a5593ec4f3ca7d195583a138c3cc50b1a1"
Q="e9257e668e707d2adb096bb4669372d0c06c8d8587e93dc52a19b3a60c6bc16d"
B="c754ff01774ca995e13f34c3438bc16c4e7ec127aadfe0f41810e19ab5dca271"
BID=dict(launch=B,pid=2522381,ticks=712683210)

def guard(code):
    need(HOME.name.startswith("tw158-next.") and D==q.D and q.HERE==Path.cwd()
         and q.HERE in (W,Y) and q.left()>0,"window and scope")
    for folder,key in [(HOME,code),(Y,P),(W,Q),(B5,B),
                       (CHECK,"e0bce03df74fd0c8ca7ac1365bc06246bc3bac5b882744307efe7e6e880f58d3"),
                       (HE,"dab45c39c9716c79a1b8bfb74f2647ce98a9301a0dc88476d08b9231c237e7e3")]:
        q.verify(folder,key)
    for folder,pid,ticks,digest in [
        (W,2451432,709500496,"6c3553c5b42f9567a7889bf999ef0c90b28922914546a7e2dc79440b3c312577"),
        (Y,2414990,707452573,"b517879cbf7ad864a9276c12bbf213a24651e7be50b9b918492b677585f6d0c0")]:
        pin(folder/"failure.json",digest)
        need(not q.alive(pid,ticks),"old controller")
    need(q.read(B5/"identity.json")==BID and not (B5/"failure.json").exists(),"B5")
    pin(CHECK/"checks.sha256","b4f72819f3c5b698002c34b1386369292aefccf4c6b6dafff5227affb446e91f")
    sp.run(["sha256sum","--quiet","-c","checks.sha256"],cwd=CHECK,check=True)
    pin(Y/"part-012/A.score.json","3e6dea2dc01980f392d7bd9a7a082a108215f8af8cac4bf254335aeb27f29444")
    need(q.read(CHECK/"012A.json")==q.read(Y/"part-012/A.score.json"),"A12")
    for arm in "AB":
        need(q.read(CHECK/("011"+arm+".json"))==q.read(Y/"part-011"/(arm+".score.json")),"regrade")

def prior(folder):
    sp.run(["sha256sum","--quiet","-c","results.sha256"],cwd=folder,check=True)
    need(q.read(folder/"compare.json")["non_regression"],"prior pair")

def finished5():
    if q.alive(BID["pid"],BID["ticks"]):
        return False
    need(q.read(B5/"terminal.json")["reason"]=="paired","B5 not paired")
    prior(W/"part-005")
    return True

def record(i):
    if q.HERE==W:
        import queue151 as s
        rec=s.preflight(Q)[i]
        plan=q.call([*s.PROGRAM,"plan",i])
    else:
        rec=q.grade.read_catalog(Y)[i]
        plan=q.call(["python3","-B","serial142.py","plan",D,i])
    need(rec["index"]==i and rec["plan"]==plan,"frozen plan")
    return rec

def score_call(args,timeout=300):
    if len(args)==9 and args[2:4]==["score142.py","collect"] and args[6]==12:
        args=[q.PREFIX,"-B",CHECK/"rescore158.py",*args[6:]]
    elif len(args)==7 and args[3]=="score" and args[4] in (11,12):
        args=[q.PREFIX,"-B",CHECK/"rescore158.py",*args[4:]]
    return original(args,timeout)

original=q.call

def run32(folder,rec,arm,ready,code):
    import queue151 as s
    i=rec["index"]
    seconds=rec["seconds"]
    arms=2 if arm=="A" else 1
    tag=s.f.tag(i,arm)
    q.log("waiting",tag=tag,earliest=ready,remaining=int(q.left()))
    while q.wait_for_slot(tag,ready,seconds,arms):
        guard(code)
        need(record(i)==rec,"recheck")
        if not q.enough(q.left(),seconds,arms):
            return None
        cmd=["python3","-B",str(q.ADMIT),"--config",str(q.R/"YYP_LEASE_CONFIG.json"),
             "--wait-seconds","90","tp4",tag,"--","timeout","-k","95s",
             str(seconds+170)+"s",*s.PROGRAM,"run",str(i),arm]
        q.log("main",tag=tag)
        with (folder/(arm+".log")).open("a") as sink:
            proc=sp.run(cmd,stdout=sink,stderr=sp.STDOUT)
        candidates=list(q.R.glob(tag+".*"))
        if proc.returncode==75 and not candidates:
            time.sleep(10)
            continue
        need(proc.returncode==0 and len(candidates)==1,"MAIN terminal")
        end=time.time()
        q.log("released",owner=candidates[0].name)
        guard(code)
        s.audit(candidates[0],folder,i,arm)
        return end+q.HANDOFF
    return None

def one(code,i,arm,ready):
    guard(code)
    need(finished5() and arm in ("A","B") and 0<=i<123,"handoff")
    need(i>=(6 if q.HERE==W else 12),"closed")
    prior(q.HERE/f"part-{i-1:03d}")
    rec=record(i)
    folder=q.HERE/f"part-{i:03d}"
    if arm=="A":
        need(i!=12 or q.HERE==W,"preserve A12")
        folder.mkdir(mode=0o700)
        q.save(folder/"plan.json",rec)
    else:
        need((folder/"A.score.json").is_file(),"missing A")
    need(q.read(folder/"plan.json")==rec and not list(folder.glob(arm+".*")),"no resubmission")
    with patch.object(q,"call",side_effect=score_call):
        if q.HERE==W:
            import full151
            nxt=run32(folder,rec,arm,ready,code)
            compare=full151.compare
        else:
            nxt=q.arm_run(folder,rec,arm,ready,P)
            compare=q.grade.compare
    if nxt is None:
        return dict(stop="budget")
    if arm=="B":
        pair=compare(q.read(folder/"A.score.json"),q.read(folder/"B.score.json"),i,rec["plan"]["spec"])
        q.save(folder/"compare.json",pair)
        with (folder/"results.sha256").open("x") as dst:
            for path in sorted(folder.iterdir()):
                if path.name!="results.sha256":
                    dst.write(sha256(path.read_bytes()).hexdigest()+"  "+path.name+"\n")
        q.log("compared",result=pair)
        if not pair["non_regression"]:
            return dict(stop="regression")
    return dict(ready=nxt)

def dispatch(code,folder,*args):
    sp.run([q.PREFIX,"-B",str(Path(__file__)),*args,code],cwd=folder,check=True)

def schedule(code):
    guard(code)
    while not finished5():
        need(q.left()>0,"window")
        time.sleep(5)
    prior(Y/"part-011")
    # Independent cooldowns. Only one MAIN child is alive at a time.
    ready={Y:q.read(Y/"failure.json")["utc"]+q.HANDOFF,
           W:q.read(B5/"terminal.json")["utc"]+q.HANDOFF}
    cursor={Y:(12,"B"),W:(6,"A")}
    while cursor:
        for folder in (Y,W):
            if folder not in cursor:
                continue
            i,arm=cursor[folder]
            p="64" if folder==Y else "32"
            key=p+"-"+str(i)+arm
            rec=q.read(folder/"catalog.json")["records"][i]
            if not q.enough(q.left(),rec["seconds"],2 if arm=="A" else 1):
                q.log("budget",key=key,remaining=int(q.left()))
                del cursor[folder]
                continue
            dispatch(code,folder,"one",str(i),arm,str(ready[folder]),key)
            result=q.read(HOME/(key+".json"))
            if "stop" in result:
                if result["stop"]=="regression":
                    return "regression-"+key
                del cursor[folder]
                continue
            ready[folder]=result["ready"]
            if arm=="B" and i==122:
                del cursor[folder]
            else:
                cursor[folder]=(i,"B") if arm=="A" else (i+1,"A")
    return "window-or-catalog-limit-review"

if __name__=="__main__":
    os.umask(0o077)
    action,*args,code=sys.argv[1:]
    guard(code)
    if action=="preflight":
        for i in ((6,11,12,13) if q.HERE==W else (12,13)):
            record(i)
        q.log("preflight",folder=q.HERE.name,remaining=int(q.left()),prior=finished5())
    elif action=="one":
        i,arm,ready,key=args
        parent=q.read(HOME/"identity.json")
        need(parent["pid"]==os.getppid() and q.alive(parent["pid"],parent["ticks"])
             and parent["launch"]==code and key==("32" if q.HERE==W else "64")+"-"+i+arm,"parent")
        q.save(HOME/(key+".json"),one(code,int(i),arm,float(ready)))
    else:
        need(action=="start" and q.HERE==Y,"start")
        ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19])
        q.save(HOME/"identity.json",dict(pid=os.getpid(),ticks=ticks,launch=code))
        try:
            status=schedule(code)
        except BaseException as e:
            q.save(HOME/"failure.json",dict(error=type(e).__name__,utc=time.time()))
            raise
        q.save(HOME/"terminal.json",dict(reason=status,utc=time.time()))
        q.log("terminal",reason=status)
