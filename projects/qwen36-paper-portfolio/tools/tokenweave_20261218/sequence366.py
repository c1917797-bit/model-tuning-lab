"""Guard the S366 candidate checks. No requeue on ambiguous terminal state."""
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import time

import stable366 as job
from stable366 import HERE, ROOT, SEALED, base, require, digest


def same_process(d):
    try:
        suffix=Path(f"/proc/{d['pid']}/stat").read_text().rsplit(")",1)[1].split()
    except FileNotFoundError:
        return False
    return suffix[0]!="Z" and int(suffix[19])==d["ticks"]


def record(event,**fields):
    print(json.dumps(dict(event=event,utc=time.strftime("%FT%TZ",time.gmtime()),
                          **fields),sort_keys=True),flush=True)


def prerequisites(r,w):
    for i in (2,1):
        audit=r.read(SEALED/f"r{i}.audit.json")
        require(r.read(SEALED/f"d{i}.dispatch.log")==audit, "unconfirmed natural control")
        label=base.select_round(i)+"-"+job.ORIGINAL[:10]
        owner,=ROOT.glob(label+".*")
        require(base.terminal(r,ROOT,label,w)==audit["scheduler"] and
                audit["audit"]["owner"]==owner.name and audit["round"]==i and
                digest(owner/"SHA256SUMS")==audit["audit"]["manifest"] and
                audit["audit"]["blocks"]==924 and audit["comparison"]["native_capacity_exact"],
                "natural-pool divergence or insufficient evidence")
    require(r.read(SEALED/"d1.exit.json")==dict(status=0),"predecessor")


def run_stage(r,w,pin,k,i):
    state=r.q.D.parent/".main-state"
    label=job.label(k,i,pin)
    script=str(HERE/"stable366.py")
    task=f"q{k}-b{i}"
    require(r.read(HERE/f"plan{k}.json")["wheel"]==job.SHA,"preflight")
    if i==2:
        first=r.read(HERE/f"q{k}-b1.json")
        if not (first["full_admission"] and first["http_matches_expected"]):
            record("not_admitted",task=task,reason="first burst incomplete or not in expected order")
            return False
    require(not list(ROOT.glob(label+".*")) and not list(state.glob("tp4-"+label+".*")),
            "existing stage, no retry")
    cmd=[sys.executable,"-B",str(r.q.MAIN),"--config",str(ROOT/"YYP_LEASE_CONFIG.json"),
         "--wait-seconds","60","tp4",label,"--","timeout","-k","95s","2540s",
         sys.executable,"-B",script,"run",str(k),str(i),pin]
    attempt=0
    while True:
        base.remaining(r,w,ROOT,"wait")
        if (state/"tp4.json").exists():
            time.sleep(8)
            continue
        info=sp.check_output(["npu-smi","info"],text=True,timeout=20)
        if sorted(re.findall(r"No running processes found in NPU ([2345])\s",info))!=list("2345"):
            time.sleep(8)
            continue
        require(not list(ROOT.glob(label+".*")),"owner appeared")
        job.bind(pin)
        base.remaining(r,w,ROOT,"wait")
        log=HERE/f"{task}.main.{attempt}.log"
        record("request",task=task,attempt=attempt,label=label)
        with log.open("x") as f:
            status=sp.run(cmd,stdout=f,stderr=sp.STDOUT).returncode
        trace=base.receipt(log,state,label)
        record("closed",task=task,status=status,trace=trace.name)
        action=base.disposition(status,len(list(ROOT.glob(label+".*"))),(trace/"admission.json").is_file())
        if action=="audit":
            break
        require(r.read(trace/"admission_denied.json")["status"]==75,"unconfirmed refusal")
        attempt+=1
        time.sleep(15)
    with (HERE/f"{task}.readback").open("x") as out:
        sp.run([sys.executable,"-B",script,"audit",str(k),str(i),pin],
               timeout=base.AUDIT_SECONDS,stdout=out,check=True)
    rep=r.read(HERE/f"{task}.json")
    require(rep==r.read(HERE/f"{task}.readback") and rep["scheduler"]==trace.name,"result")
    record("audited",task=task,admission=rep["full_admission"],ordered=rep["http_matches_expected"],
           vs_a=rep["independent_native"]["matched"],owner=rep["owner"],
           vs_previous=rep["self"]["comparison"]["matched"] if i==2 else None)
    return True


def main(pin):
    r,w,_=job.bind(pin)
    base.remaining(r,w,ROOT,"wait")
    record("await_R1",pin=pin)
    pred=r.read(SEALED/"d1.pid.json")
    require(pred["pin"]==job.ORIGINAL and pred["round"]==1,"predecessor identity")
    until=time.monotonic()+3210
    while not (SEALED/"d1.exit.json").exists():
        require(time.monotonic()<until and same_process(r.read(SEALED/"after364.pid.json")),"interrupted")
        time.sleep(5)
    prerequisites(r,w)
    record("both_controls_passed")
    # Two distinct runs are necessary to test self-repeatability in each profile.
    for k in (64,32):
        for i in (1,2):
            time.sleep(24)
            run_stage(r,w,pin,k,i)
    record("done")


if __name__=="__main__":
    os.umask(0o077)
    main(sys.argv[1])
