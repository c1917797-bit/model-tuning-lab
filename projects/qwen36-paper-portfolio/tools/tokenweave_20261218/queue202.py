"""One free BS32 arm per MMLU handoff. No lock manipulation, service reuse or replay."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import time

import qualify202 as q
from plan160 import score, check, digest, read, save
import lease169 as lease
import run162 as runner

HERE=Path(__file__).resolve().parent
E=HERE.parent
B=E.parent
D=B/"continuation-7d-20261217T090302Z/hypic-c16-v030.ij5eJbRr"
L=B/"continuation-48h-20261226T090302Z.78m6y5ZG"
U=L/"tw195-resume.4gXHL2fW"
Z=L/"tw200-fill.Sf0MITCl"
Q=E/"tw202-proof.mFYgGbSr"
PROOFS={32:"8359b86efd41ac54e008f2f5dc6d0d24ec80593eae230a5dd4ede962d437281d",64:"53a84cac226cbc9db3dbe030c5521097e7a190c7bfbacce2da53d6ca17954a9b"}
MAIN=B/"v030-main-priority-admission.szAJtGnJ/main_admit.py"
PROGRAM=[sys.executable,"-B",str(HERE/"queue202.py")]
PLAN=D/"tw160-preflight.SNAKLqFd"


def schedule():
    return [(k,f"q{k}-r{r}-{a}") for r in (1,2,3) for k in (32,64) for a in "ab"]


def guard(pin):
    check(E.name==q.ROOT and HERE.name.startswith("tw202-pairs.")
          and digest(MAIN)=="58d9b7e0f927a409ac5b12d5b5c6e233b68294adaa60cd0076bf963e8c2a1596"
          and digest(HERE/"launch.sha256")==pin,"binding")
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=HERE,check=True)
    lease.WINDOWS[E.name]=(q.probe.WINDOW,q.probe.CFG)
    return lease.bound(D.parent,E)[0]


def live(window):
    left=lease.remaining(window,time.clock_gettime(time.CLOCK_BOOTTIME),time.time(),
                         Path("/proc/sys/kernel/random/boot_id").read_text().strip(),os.getuid())
    check(left>2100 and shutil.disk_usage(E).free>10*1024**3,"budget")
    return int(left)


def log(event,**kw):
    print(json.dumps(dict(event=event,utc=time.strftime("%FT%TZ",time.gmtime()),**kw)),flush=True)


def owner(key):
    found,=E.glob("tw-"+key+".*")
    check(found.resolve(strict=True)==found and read(found/"exit_code")==0,"incomplete MAIN")
    return found


def child(action,k,key):
    check((k,key) in schedule(),"arm")
    t=score.context(D,k)
    t.unified=True
    args=t,PLAN,Q/f"proof{k}.json",PROOFS[k]
    if action=="run":
        runner.run(*args,key)
        return
    plan=runner.client.qualification(*args)
    slot,=[s for s in plan["slots"] if s["key"]==key]
    if action=="check":
        print(k,plan["common"],[s["key"] for s in plan["slots"]],flush=True)
        return
    if action=="inspect":
        item,_=runner.inspect(t,plan,slot,owner(key),PROOFS[k])
        check(item["eligible"] and (slot["arm"]=="A" or item["direct_calls"]>0),"takeover")
        save(HERE/(key+".json"),item)
        log("scored",key=key,owner=item["owner"],metrics=item["metrics"])
        return
    check(action=="report","action")
    result=runner.report(*args,[owner(s["key"]) for s in plan["slots"]])
    save(HERE/f"report{k}.json",result)
    log("timing_only",profile=k,median=result["median_gain_pct"])


def handoff():
    for path in (U,Z):
        check(not (path/"failure.json").exists(),"MMLU failure")
        if (path/"terminal.json").is_file():
            continue
        events=(path/"queue.log").read_text().splitlines()
        for line in reversed(events):
            if line.startswith("{") and '"event": "released"' in line:
                return json.loads(line)["owner"]
        return ""
    return None


def take(pin,window,k,key,previous):
    name="tw-"+key
    log("waiting",key=key,previous=previous)
    while True:
        left=live(window)
        current=handoff()
        if (current is not None and (not current or current==previous)) or (D.parent/".main-state/tp4.json").exists():
            time.sleep(3)
            continue
        check(not list(E.glob(name+".*")),"duplicate")
        info=sp.check_output(["npu-smi","info"],text=True,timeout=20)
        if sorted(re.findall(r"No running processes found in NPU ([2345])\s",info))!=list("2345"):
            time.sleep(4)
            continue
        guard(pin)
        log("main",key=key,after=current,remaining=left)
        with (HERE/(key+".log")).open("a") as out:
            ret=sp.run([sys.executable,"-B",str(MAIN),"--config",str(E/"YYP_LEASE_CONFIG.json"),
                        "--wait-seconds","60","tp4",name,"--","timeout","-k","95s","1710s",
                        *PROGRAM,"run",pin,str(k),key],cwd=HERE,stdout=out,stderr=sp.STDOUT)
        if ret.returncode==75 and not list(E.glob(name+".*")):
            time.sleep(8)
            continue
        check(ret.returncode==0,"MAIN terminal")
        path=owner(key)
        log("released",key=key,owner=path.name)
        sp.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=path,check=True)
        return current


def collect(pin,window):
    live(window)
    check(not any(list(E.glob("tw-"+key+".*")) for _,key in schedule()),"existing owner")
    ident=dict(pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
               launch=pin,job=HERE.name,proofs=PROOFS,until=window["utc_stop"])
    save(E/"tw202-claim.json",ident)
    save(HERE/"identity.json",ident)
    prev=handoff()
    for k,key in schedule():
        prev=take(pin,window,k,key,prev)
        sp.run([*PROGRAM,"inspect",pin,str(k),key],check=True,cwd=HERE)
        if key.endswith("r3-b"):
            sp.run([*PROGRAM,"report",pin,str(k),key],check=True,cwd=HERE)
        time.sleep(20)
    save(HERE/"terminal.json",dict(timing_only=True,reports=[digest(HERE/f"report{k}.json") for k in (32,64)]))


if __name__=="__main__":
    os.umask(0o077)
    act,stamp,*args=sys.argv[1:]
    window=guard(stamp)
    if act=="collect":
        try:
            collect(stamp,window)
        except Exception as exc:
            save(HERE/"failure.json",dict(error=str(exc)[:300]))
            raise
    else:
        child(act,int(args[0]),args[1])
