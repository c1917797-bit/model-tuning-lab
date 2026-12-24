"""One new diagnostic per sealed free job, using the existing MAIN admission."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import time

from admit174 import ADMIT_SHA, PY, emit, stamp
from native176 import HERE, release_source, label, check, digest, lease, read, save, diag
from retry174 import denied


def prior_ready(root,prior):
    check(prior in ("tw174-long64-ozx7grpj","tw174-long64-gvfrpp0e","tw170-q32-017b","tw170-q64-017b",
                    "tw170-q32-020a","tw170-q64-020a"),"unexpected handoff")
    matches=list(root.glob(prior+".*"))
    check(len(matches)<=1,"prior duplicated")
    if not matches or not (matches[0]/"exit_code").is_file():
        return False
    check(read(matches[0]/"exit_code")==0,"prior failed")
    return True


def queue(d,k,key,prior):
    n=HERE.parent
    w,meta=lease.bound(d.parent,n)
    cfg=n/"YYP_LEASE_CONFIG.json"
    control=d.parent/".main-state"
    admission=n.parent/"v030-main-priority-admission.szAJtGnJ/main_admit.py"
    manifest=HERE/"launch.sha256"
    tag=label(k)
    program=[PY,"-B",str(HERE/"native176.py")]
    args=[str(d),str(k),key]
    target=read(HERE/"target.json")[str(k)]
    original,_,free_tag=release_source(n,k)
    if k==64:
        check(prior==free_tag,"Q64 requires a successful free replay")
    source=original/f"result-{k}.json"
    deadline=time.monotonic()+5400

    def guard():
        remaining=lease.remaining(w,time.clock_gettime(time.CLOCK_BOOTTIME),time.time(),
                                  Path("/proc/sys/kernel/random/boot_id").read_text().strip(),os.getuid())
        check(digest(admission)==ADMIT_SHA and digest(manifest)==key and digest(source)==target
              and not list(n.glob(tag+".*")) and remaining>diag.LIMIT[k]+650
              and not (HERE/f"result-{k}.json").exists(),"budget or duplicate")

    guard()
    prior_ready(n,prior)
    rec=dict(pid=os.getpid(),start_ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
             label=tag,source=target,lease=meta,key=key,prior=prior,started=stamp())
    save(HERE/f"identity-{k}.json",rec)
    proof=json.loads(sp.check_output([*program,"preflight",*args],cwd=HERE,timeout=500))
    check(proof["profile"]==k and proof["source"]==target and proof["label"]==tag
          and not proof["formal"],"source audit")
    emit("waiting",**rec)
    while time.monotonic()<deadline:
        guard()
        if not prior_ready(n,prior) or (control/"tp4.json").exists():
            time.sleep(4)
            continue
        info=sp.check_output(["npu-smi","info"],text=True,timeout=20)
        if sorted(re.findall(r"No running processes found in NPU ([2345])\s",info))!=list("2345"):
            time.sleep(4)
            continue
        guard()
        check(lease.bound(d.parent,n)[1]==meta and shutil.disk_usage(n).free>20*1024**3,"resources")
        cmd=["python3","-B",str(admission),"--config",str(cfg),"--wait-seconds","90",
             "tp4",tag,"--","timeout","-k","95s",str(diag.LIMIT[k]+130)+"s",*program,"run",*args]
        emit("main",label=tag)
        result=sp.run(cmd,cwd=HERE,stdout=sp.PIPE,stderr=sp.STDOUT,text=True)
        print(result.stdout,flush=True)
        owned=list(n.glob(tag+".*"))
        emit("released",rc=result.returncode,owners=[o.name for o in owned])
        if result.returncode==75 and not owned:
            path,=[x.split("=",1)[1] for x in result.stdout.splitlines() if x.startswith("scheduler_evidence=")]
            check(denied(Path(path)/"admission_denied.json",control,tag),"unknown admission")
            time.sleep(10)
            continue
        check(result.returncode==0 and len(owned)==1 and read(owned[0]/"exit_code")==0,"MAIN")
        data=json.loads(sp.check_output([*program,"audit",*args],cwd=HERE,timeout=450))
        check(data["profile"]==k and data["owner"]==owned[0].name and data["source"]==target,"audit")
        save(HERE/f"result-{k}.json",data)
        emit("audited",matched=data["comparison"]["matched"],formal=False)
        return
    raise TimeoutError("no slot")


if __name__=="__main__":
    os.umask(0o077)
    d,num,key,prior=sys.argv[1:]
    queue(Path(d),int(num),key,prior)
