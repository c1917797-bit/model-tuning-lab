"""Resume a proven unadmitted S174 arm. No reacquisition after an owner exists."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import time

import admit174 as a
from admit174 import HERE,diag,check,digest,read,save,emit,lease,PY


def stale(rec):
    path=Path(f"/proc/{int(rec['pid'])}/stat")
    try:
        ticks=int(path.read_text().rsplit(")",1)[1].split()[19])
    except FileNotFoundError:
        return True
    return ticks!=rec["start_ticks"]


def denied(path,control,name):
    check(path.parent.parent==control and path.resolve(strict=True)==path and
          path.parent.name.startswith("tp4-"+name+".") and path.name=="admission_denied.json","evidence")
    obj=read(path)
    return obj["status"]==75 and obj["reason"]=="another TP4 reservation has priority"


def resume(d,k,origin,key,pin,prior):
    n=HERE.parent
    pilot=origin/f"{k}.json"
    label=diag.label(k)
    control=d.parent/".main-state"
    program=[PY,"-B",str(HERE/"long174.py")]
    admission=n.parent/"v030-main-priority-admission.szAJtGnJ/main_admit.py"
    manifest=HERE/"launch.sha256"
    rec=read(HERE/f"identity-{k}.json")
    check(digest(manifest)==key==rec["key"] and rec["label"]==label and stale(rec)
          and rec["pilot"]==digest(pilot) and rec["previous"]==prior and
          digest(Path(__file__))==pin,"identity")
    check(not list(n.glob(label+".*")) and not (HERE/f"result-{k}.json").exists(),"already launched")
    a.ready_coverage(read(pilot),k)
    window,meta=lease.bound(d.parent,n)
    check(rec["lease"]==meta,"window")
    old=(HERE/f"{k}.log").read_text().splitlines()
    def refusal(lines):
        match,=[x.split("=",1)[1] for x in lines if x.startswith("scheduler_evidence=")]
        return denied(Path(match)/"admission_denied.json",control,label)
    check(refusal(old) and any(x.startswith("{") and json.loads(x).get("owners")==[]
          and json.loads(x).get("rc")==75 for x in old),"no admission rejection")
    args=[str(d),str(k),key]
    previous,=n.glob(prior+".*")
    check(read(previous/"exit_code")==0,"previous")
    save(HERE/f"resume-{k}.json",dict(pid=os.getpid(),start_ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
         code=pin,original=rec,prior_log=digest(HERE/f"{k}.log"),utc=a.stamp()))
    sp.run([*program,"preflight",*args],cwd=HERE,check=True,timeout=140)
    emit("waiting",label=label)
    end=time.monotonic()+3600
    while time.monotonic()<end:
        left=lease.remaining(window,time.clock_gettime(time.CLOCK_BOOTTIME),time.time(),
                             Path("/proc/sys/kernel/random/boot_id").read_text().strip(),os.getuid())
        check(left>max(2200,diag.LIMIT[k]+500) and not list(n.glob(label+".*")),"time or owner")
        if (control/"tp4.json").exists():
            time.sleep(4)
            continue
        info=sp.check_output(["npu-smi","info"],text=True,timeout=20)
        if sorted(re.findall(r"No running processes found in NPU ([2345])\s",info))!=list("2345"):
            time.sleep(4)
            continue
        check(digest(admission)==a.ADMIT_SHA and lease.bound(d.parent,n)[1]==meta
              and shutil.disk_usage(n).free>20*1024**3,"resources")
        cmd=["python3","-B",str(admission),"--config",str(n/"YYP_LEASE_CONFIG.json"),"--wait-seconds","90",
             "tp4",label,"--","timeout","-k","95s",str(diag.LIMIT[k]+130)+"s",*program,"run",*args]
        emit("main",label=label)
        result=sp.run(cmd,cwd=HERE,stdout=sp.PIPE,stderr=sp.STDOUT,text=True)
        print(result.stdout,flush=True)
        owned=list(n.glob(label+".*"))
        emit("released",rc=result.returncode,owners=[o.name for o in owned])
        if result.returncode==75 and not owned and refusal(result.stdout.splitlines()):
            time.sleep(8)
            continue
        check(result.returncode==0 and len(owned)==1 and read(owned[0]/"exit_code")==0,"MAIN")
        data=json.loads(sp.check_output([*program,"audit",*args],cwd=HERE,timeout=400))
        check(data["profile"]==k and data["owner"]==owned[0].name and data["wheel"]==diag.WHEEL,"replay")
        save(HERE/f"result-{k}.json",data)
        emit("audited",profile=k,formal=False)
        return
    raise TimeoutError("no slot")


if __name__=="__main__":
    os.umask(0o077)
    d,num,origin,key,pin,prior=sys.argv[1:]
    resume(Path(d),int(num),Path(origin),key,pin,prior)
