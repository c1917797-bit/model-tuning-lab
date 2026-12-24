"""One bounded quality arm through MAIN. No lock manipulation, resubmission or old process control."""
from pathlib import Path
import json
import os
import re
import shutil
import subprocess as sp
import sys
import time
from datetime import datetime

import long174 as diag
from long174 import check,digest,read,save,HERE,lease

ADMIT_SHA="58d9b7e0f927a409ac5b12d5b5c6e233b68294adaa60cd0076bf963e8c2a1596"
PY="/usr/bin/python3.11"


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())


def emit(event,**fields):
    print(json.dumps(dict(event=event,utc=stamp(),**fields),sort_keys=True),flush=True)


def ready_coverage(receipt,k):
    check(receipt["wheel"]==diag.WHEEL and receipt["diagnostic_only"] and not receipt["formal"]
          and receipt["versus_native"]["profile"]==k and receipt["versus_native"]["count"]==128
          and receipt["proof"]["resident"]==(692 if k==64 else 0)
          and len(set(receipt["proof"]["pids"]))==4,"pilot")
    check(receipt["proof"]["input_checks"]==receipt["proof"]["output_checks"]
          ==len(receipt["proof"]["projection_rows"])*756,"pilot numerical")
    # The long prompt is required even if its projection or VTC guard never fired on short prompts.
    check(not receipt["versus_native"]["frozen"]["lost"],"new task regression")


def queue(archive,k,key,pilot,prior):
    n=HERE.parent
    w,meta=lease.bound(archive.parent,n)
    cfg=n/"YYP_LEASE_CONFIG.json"
    control=archive.parent/".main-state"
    admission=n.parent/"v030-main-priority-admission.szAJtGnJ/main_admit.py"
    check(digest(admission)==ADMIT_SHA and digest(HERE/"launch.sha256")==key,"program")
    check(prior in ("tw170-q64-014b","tw170-q32-017a","tw170-q64-017a","tw170-q32-017b",
                    "tw170-q64-017b","tw170-q32-020a","tw170-q64-020a"),"handoff")
    data=read(pilot)
    ready_coverage(data,k)
    owner=n/data["owner"]
    check(owner.resolve(strict=True)==owner and owner.parent==n and owner.name.startswith(f"tw173-q{k}-")
          and digest(owner/"SHA256SUMS")==data["manifest"] and
          digest(owner/"candidate.sha256")==data["candidate"] and read(owner/"exit_code")==0,"pilot closure")
    earliest=datetime.fromisoformat((owner/"ended_target_clock").read_text().strip()).timestamp()+310
    end=time.monotonic()+2100
    label=diag.label(k)
    program=[PY,"-B",str(HERE/"long174.py")]
    args=[str(archive),str(k),key]
    def left():
        return lease.remaining(w,time.clock_gettime(time.CLOCK_BOOTTIME),time.time(),
                               Path("/proc/sys/kernel/random/boot_id").read_text().strip(),os.getuid())
    check(left()>diag.LIMIT[k]+1000 and shutil.disk_usage(n).free>20*1024**3,"resources")
    identity=dict(pid=os.getpid(),start_ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
                  pilot=digest(pilot),label=label,previous=prior,lease=meta,key=key,utc=stamp())
    save(HERE/f"identity-{k}.json",identity)
    sp.run([*program,"preflight",*args],check=True,cwd=HERE,timeout=140)
    emit("waiting",**{a:b for a,b in identity.items() if a!="utc"})
    while time.monotonic()<end and left()>max(2200,diag.LIMIT[k]+500):
        check(not list(n.glob(label+".*")),"duplicate")
        previous=list(n.glob(prior+".*"))
        check(len(previous)<=1,"prior owners")
        if (previous and (previous[0]/"exit_code").is_file() and time.time()>=earliest
                and not (control/"tp4.json").exists()):
            check(read(previous[0]/"exit_code")==0,"previous failure")
            info=sp.check_output(["npu-smi","info"],text=True,timeout=20)
            if sorted(re.findall(r"No running processes found in NPU ([2345])\s",info))==list("2345"):
                break
        time.sleep(3)
    else:
        raise TimeoutError("no slot")
    check(digest(admission)==ADMIT_SHA and lease.bound(archive.parent,n)[1]==meta,"changed")
    emit("main",label=label,after=previous[0].name)
    cmd=["python3","-B",str(admission),"--config",str(cfg),"--wait-seconds","90",
         "tp4",label,"--","timeout","-k","95s",str(diag.LIMIT[k]+130)+"s",*program,"run",*args]
    rc=sp.run(cmd,cwd=HERE).returncode
    owned=list(n.glob(label+".*"))
    emit("released",rc=rc,owners=[o.name for o in owned])
    check(rc==0 and len(owned)==1 and read(owned[0]/"exit_code")==0,"MAIN")
    result=json.loads(sp.check_output([*program,"audit",*args],cwd=HERE,timeout=400))
    check(result["profile"]==k and result["owner"]==owned[0].name and result["wheel"]==diag.WHEEL,"audit")
    save(HERE/f"result-{k}.json",result)
    emit("audited",profile=k,vs_native=result["vs_native"]["measured_exact"],
         vs_previous=result["vs_previous"]["measured_exact"],formal=False)


if __name__=="__main__":
    os.umask(0o077)
    d,num,key,pilot,prior=sys.argv[1:]
    queue(Path(d),int(num),key,Path(pilot),prior)
