"""One-shot Q64 quality continuation. A successful free result is mandatory.

The controlled run is for attribution only. No timing or lossless credit.
"""
from pathlib import Path
import os
import subprocess as sp
import sys
import time

import json
import queue176
from native176 import HERE, check, digest, read, save, lease, release_source, diag
from admit174 import emit, stamp

PARENT="tw174-long64-gvfrpp0e.9m64qnwH"


def live(rec):
    path=Path("/proc")/str(rec["pid"])/"stat"
    try:
        fields=path.read_text().rsplit(")",1)[1].split()
    except FileNotFoundError:
        return False
    return fields[0]!="Z" and int(fields[19])==rec["start_ticks"]


def decision(free,loc,order):
    metrics=free["vs_native"]
    m=metrics["measured_exact"]
    proof=free["proof"]
    n=len(proof["projection_rows"])
    check(free["profile"]==64 and free["owner"]==PARENT and free["wheel"]==diag.WHEEL
          and free["diagnostic_only"] and not free["formal"] and free["peak"]==32
          and len(set(proof["pids"]))==4 and proof["resident"]==692 and n>0
          and proof["input_checks"]==proof["output_checks"]==n*756,"source coverage")
    check(type(m) is int and 0<=m<=32 and m==loc["matched"]==order["vs_native"]["matched"]
          and 32-m==len(metrics["first_differences"])==len(loc["changes"])
          and len({x["key"] for x in loc["changes"]})==32-m,"first differences")
    return "native-order-control" if m<32 else "free-identical-no-new-job"


def isolated(module,*args):
    # The frozen Q64 adapter mutates imported transport modules once per interpreter.
    raw=sp.check_output([sys.executable,"-B",str(HERE/module),*map(str,args)],
                        cwd=HERE,timeout=420)
    return json.loads(raw)


def run(d,code):
    n=HERE.parent
    check(HERE==Path.cwd() and HERE.name.startswith("tw176-control.") and
          digest(HERE/"code.sha256")==code,"workspace")
    w,meta=lease.bound(d.parent,n)
    job,key,prior=release_source(n,64)
    rec=read(job/"identity-64.json")
    owner,=n.glob(prior+".*")
    check(rec["key"]==key and rec["label"]==prior and rec["lease"]==meta and
          (rec["pid"],rec["start_ticks"])==(2658481,717972476) and
          owner.name==PARENT and owner.resolve()==owner,"source")
    def guard():
        remaining=lease.remaining(w,time.clock_gettime(time.CLOCK_BOOTTIME),time.time(),
            Path("/proc/sys/kernel/random/boot_id").read_text().strip(),os.getuid())
        check(remaining>diag.LIMIT[64]+1200 and lease.bound(d.parent,n)[1]==meta,"window")
    guard()
    tick=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19])
    save(HERE/"watch.json",dict(pid=os.getpid(),start_ticks=tick,utc=stamp(),code=code,
                                 owner=owner.name,lease=meta))
    emit("observing",owner=owner.name)
    until=time.monotonic()+3000
    while live(rec):
        guard()
        check(time.monotonic()<until,"source still active")
        time.sleep(5)
    check(read(owner/"exit_code")==0,"failed free job")
    path=job/"result-64.json"
    pin=digest(path)
    sp.run(["sha256sum","--quiet","-c","code.sha256"],cwd=HERE,check=True)
    raw=sp.check_output([sys.executable,"-B",str(job/"long174.py"),"audit",str(d),"64",key],
                        cwd=job,timeout=420)
    check(raw==path.read_bytes() and digest(path)==pin,"source replay")
    free=read(path)
    loc=isolated("positions176.py",d,job,64,pin)
    order=isolated("order174.py",d,64,job)
    action=decision(free,loc,order)
    save(HERE/"positions.json",loc)
    save(HERE/"order.json",order)
    save(HERE/"decision.json",dict(action=action,source=pin,owner=PARENT,formal=False,
        matched=loc["matched"],positions=digest(HERE/"positions.json"),order=digest(HERE/"order.json")))
    emit("free-audited",action=action,matched=loc["matched"],source=pin)
    if action=="free-identical-no-new-job":
        return action
    guard()
    check(not any("64" in read(p) for p in n.glob("tw176-control.*/target.json")) and
          not list(n.glob("tw176-order64-*")),"existing Q64 control")
    save(HERE/"target.json",{"64":pin})
    check(digest(HERE/"code.sha256")==code,"code")
    with (HERE/"launch.sha256").open("xb") as manifest:
        manifest.write((HERE/"code.sha256").read_bytes())
        for name in ("target.json","positions.json","order.json","decision.json","watch.json"):
            manifest.write(f"{digest(HERE/name)}  {name}\n".encode())
    launch=digest(HERE/"launch.sha256")
    queue176.queue(d,64,launch,prior)
    other=digest(HERE/"result-64.json")
    result=isolated("response179.py",d,64,job,HERE,pin,other)
    save(HERE/"three.json",result)
    emit("control-audited",same=result["release_vs_control"],exact=result["response_control_exact"])
    return "control-closed"


if __name__=="__main__":
    os.umask(0o077)
    try:
        outcome=run(Path(sys.argv[1]),sys.argv[2])
    except BaseException as ex:
        emit("failed",reason=type(ex).__name__)
        raise
    save(HERE/"terminal.json",dict(utc=stamp(),outcome=outcome,formal=False))
