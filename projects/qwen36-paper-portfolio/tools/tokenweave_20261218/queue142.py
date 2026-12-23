"""Bounded continuation of S141. No lock manipulation, service reuse or automatic resubmission."""
import json
import os
from datetime import datetime
from pathlib import Path
import re
import subprocess
import sys
import time

import score142 as grade
from smoke57 import need, pin
from hashlib import sha256

HERE=Path(__file__).resolve().parent
D=HERE.parent
R=D.parent
J=D/"tw141-gsm.YlcM0f9R"
K=D/"tw141-score.rfc2A5aT"
ADMIT=R.parent/"v030-main-priority-admission.szAJtGnJ/main_admit.py"
BOOT="c8932133-701b-41a3-85ff-80c7036e788c"
STOP=datetime.fromisoformat("2026-12-24T09:03:02+00:00").timestamp()
HANDOFF=310
PREFIX="/usr/bin/python3.11"


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    with path.open("x") as f:
        json.dump(data,f,sort_keys=True,allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def log(event, **fields):
    print(json.dumps(dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
                          event=event,**fields),sort_keys=True),flush=True)


def checked(folder, expected):
    pin(folder/"launch.sha256", expected)
    subprocess.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=folder,check=True)


def left():
    w=read(R/"YYP_LEASE_CONFIG.json")["window"]
    lease=json.loads(pin(Path(w["path"]),w["sha256"]))
    now=time.time()
    need(lease["physical_npu"]==[2,3,4,5] and lease["uid"]==os.getuid()
         and lease["boot_id"]==BOOT==Path("/proc/sys/kernel/random/boot_id").read_text().strip()
         and datetime.fromisoformat(lease["utc_start"]).timestamp()<=now, "authorization")
    return min(STOP-now,datetime.fromisoformat(lease["utc_stop"]).timestamp()-now,
               lease["boottime_stop_seconds"]-time.clock_gettime(time.CLOCK_BOOTTIME))-180


def alive(pid,ticks):
    try:
        x=Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()
        return x[0] not in ("Z","X") and int(x[19])==ticks
    except FileNotFoundError:
        return False


def verify(stage, pin_code):
    checked(stage,pin_code)
    pin(ADMIT,"58d9b7e0f927a409ac5b12d5b5c6e233b68294adaa60cd0076bf963e8c2a1596")
    need(os.environ.get("ASCEND_RT_VISIBLE_DEVICES")=="0,1,2,3", "mapping")


def check_prior():
    checked(J,"f3d09e9dde2fe3808ecbb24f882b071dbe5f8e8ce122a9ad13bc4576f4ad00e9")
    checked(K,"d99b7e077a3551a63ec9fb5a34f4da626a0243a6c13673c340fb007781ba2219")
    done=True
    for folder,pid,birth in [(J/"relay141",2412484,707379118),(K/"grades",2412729,707386248)]:
        need((folder/"identity").read_text().split()==[str(pid),str(birth)], "changed identity")
        if not (folder/"exit").exists():
            if alive(pid,birth):
                done=False
                continue
        need((folder/"exit").read_text().strip()=="0", "previous failure")
    return done


def call(args, timeout=300):
    return json.loads(subprocess.check_output([str(x) for x in args],cwd=HERE,timeout=timeout))


def first(records):
    import score141
    out=[]
    for arm in ("A","B"):
        owner,=R.glob("tw141-q1"+arm.lower()+".*")
        need(read(owner/"exit_code")==0, "S141 owner")
        g=read(K/"grades"/(arm+".json"))
        need(g["owner"]==owner.name and g["entry"]==sha256(
             (owner/grade.s.ROLES[arm]/"ENTRY_PLAN.json").read_bytes()).hexdigest(), "S141 binding")
        out.append(g)
    subprocess.run(["sha256sum","--quiet","-c","results.sha256"],cwd=K/"grades",check=True)
    stats=grade.compare(*out,0,records[0]["plan"]["spec"])
    need(stats==read(K/"grades/compare.json")==score141.compare(*out), "S141 result")
    proof=call([PREFIX,"-B","score142.py","workers",D,owner])
    need(proof["resident"]==692, "S141 deployment")
    save(HERE/"first.json",dict(comparison=stats,proof=proof,
         receipt=sha256((K/"grades/results.sha256").read_bytes()).hexdigest()))
    return stats


def enough(remaining,seconds,arms):
    # All times in seconds. Bound waiting, execution, verification, release and the peer slot.
    return remaining > arms*(seconds+700+HANDOFF)


def wait_for_slot(tag, ready, seconds, arms):
    while enough(left(),seconds,arms):
        need(not list(R.glob(tag+".*")), "owner already exists")
        if time.time()>=ready and not (R/".main-state/tp4.json").exists():
            try:
                status=subprocess.check_output(["npu-smi","info"],text=True,timeout=20)
                if sorted(re.findall(r"No running processes found in NPU ([2345])\s",status))==list("2345"):
                    return True
            except (subprocess.TimeoutExpired,subprocess.CalledProcessError):
                pass
        time.sleep(10)
    return False


def arm_run(folder, record, arm, ready, launch):
    i=record["index"]
    tag=grade.tag(i,arm)
    seconds=record["seconds"]
    arms=2 if arm=="A" else 1
    log("waiting",tag=tag,earliest=ready,remaining=round(left()))
    while wait_for_slot(tag,ready,seconds,arms):
        verify(HERE,launch)
        need(call(["python3","-B","serial142.py","plan",D,i])==record["plan"], "changed plan")
        if not enough(left(),seconds,arms):
            return None
        cmd=["python3","-B",str(ADMIT),"--config",str(R/"YYP_LEASE_CONFIG.json"),
             "--wait-seconds","120","tp4",tag,"--","timeout","-k","95s",
             str(seconds+170)+"s","python3","-B",str(HERE/"serial142.py"),"run",str(D),str(i),arm]
        log("main",tag=tag)
        with (folder/(arm+".log")).open("a") as sink:
            proc=subprocess.run(cmd,cwd=HERE,stdout=sink,stderr=subprocess.STDOUT)
        candidates=list(R.glob(tag+".*"))
        if proc.returncode==75 and not candidates:
            time.sleep(12)
            continue
        need(proc.returncode==0 and len(candidates)==1, "MAIN did not return a unique successful owner")
        break
    else:
        return None
    ended=time.time()
    owner=candidates[0]
    need(not owner.is_symlink() and owner.is_dir() and read(owner/"exit_code")==0,"owner")
    log("released",tag=tag,owner=owner.name)
    subprocess.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=owner,check=True)
    with (folder/(owner.name+".evidence")).open("x") as dst:
        for path in sorted(owner.rglob("*")):
            need(not path.is_symlink(), "owner symlink")
            if path.is_file():
                name=str(path.relative_to(owner))
                need("\n" not in name and "\\" not in name, "manifest name")
                dst.write(sha256(path.read_bytes()).hexdigest()+"  ./"+name+"\n")
    verify(HERE,launch)
    audit=call(["python3","-B","serial142.py","audit",D,i,arm,owner])
    save(folder/(arm+".json"),audit)
    result=call([PREFIX,"-B","score142.py","collect",D,folder,i,arm,owner],timeout=600)
    save(folder/(arm+".score.json"),result)
    log("scored",owner=owner.name,correct=result["correct"],count=audit["count"],tokens=audit["tokens"])
    return ended+HANDOFF


def continue_after_zero(records, launch):
    verify(HERE,launch)
    while not check_prior():
        if left()<=0:
            return "window-before-S141"
        time.sleep(15)
    stats=first(records)
    log("S141-verified",result=stats)
    if not stats["non_regression"]:
        return "regression-S141"
    ready=(J/"relay141/exit").stat().st_mtime+HANDOFF
    for record in records[1:]:
        i=record["index"]
        if not enough(left(),record["seconds"],2):
            return f"remaining-budget-before-{i}"
        folder=HERE/f"part-{i:03d}"
        folder.mkdir(mode=0o700)
        save(folder/"plan.json",record)
        for arm in ("A","B"):
            ready=arm_run(folder,record,arm,ready,launch)
            if ready is None:
                return f"remaining-budget-{i}-{arm}"
        pair=grade.compare(read(folder/"A.score.json"),read(folder/"B.score.json"),i,record["plan"]["spec"])
        save(folder/"compare.json",pair)
        with (folder/"results.sha256").open("x") as target:
            for path in sorted(folder.iterdir()):
                if path.name!="results.sha256":
                    target.write(sha256(path.read_bytes()).hexdigest()+"  "+path.name+"\n")
        log("compared",result=pair)
        if not pair["non_regression"]:
            return f"regression-{i}"
    return "all-pairs-pending-final-audit"


if __name__=="__main__":
    os.umask(0o077)
    need(HERE.name.startswith("tw142-queue.") and D.name=="hypic-c16-v030.ij5eJbRr", "queue origin")
    action, launch=sys.argv[1:]
    verify(HERE,launch)
    records=grade.read_catalog(HERE)
    need(left()>0 and call(["python3","-B","serial142.py","plan",D,0])==read(J/"plan.json")
         and records[0]["plan"]==read(J/"plan.json"), "deployment")
    if action=="preflight":
        log("preflight",prior_terminal=check_prior(),remaining=round(left()),shards=len(records))
    else:
        need(action=="start","action")
        pid=os.getpid()
        ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19])
        save(HERE/"identity.json",dict(pid=pid,ticks=ticks,launch=launch))
        log("following",pid=pid,ticks=ticks)
        try:
            status=continue_after_zero(records,launch)
        except BaseException as e:
            save(HERE/"failure.json",dict(error=type(e).__name__,utc=time.time()))
            raise
        save(HERE/"terminal.json",dict(reason=status,utc=time.time()))
        log("terminal",reason=status)
