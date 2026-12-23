"""Queue two state diagnostics after both first quality pairs and S153.
One owner per MAIN release. Never send a signal or touch shared locks.
"""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time
from hashlib import sha256

HERE=Path(__file__).resolve().parent
D=HERE.parent
W=D/"tw151-q32.5V4GBBzv"
Y=D/"tw142-queue.utN3uESI"
G=D/"tw153-native.ppfLYx8Q"
sys.path.insert(0,str(W))
import queue151 as gate
from queue151 import need,q
R=D.parent
PROGRAM=["env",f"PYTHONPATH={D}/tw19wd:{D}/tw38-oracle.PYEzbwtI:{D}/tw22paper",
         "python3","-B",str(HERE/"state154.py")]
TAGS={"Aobs":"tw154-statea","Bobs":"tw154-stateb"}


def verify(pin):
    need(HERE==Path.cwd() and HERE.name.startswith("tw154-state.") and q.HERE==W,"stage")
    q.verify(HERE,pin)
    for folder,h in ((W,"e9257e668e707d2adb096bb4669372d0c06c8d8587e93dc52a19b3a60c6bc16d"),
                     (Y,gate.prev.PREVIOUS),(G,"e6255b98baef02958b2037f3797ccbfafddb7cbaf34006fe6e5829fce39ea31e")):
        q.checked(folder,h)
    old=q.pin(HERE/"plan.json","e972aecd7fc4619f3fce14b7b486adb8689a3d5f332bfa03fa77ccfb280b9fe8")
    need(sp.check_output(PROGRAM+["plan"],timeout=140)==old,"plan changed")


def peers():
    for path,p,t in ((W,2451432,709500496),(Y,2414990,707452573)):
        need(q.alive(p,t) and not any((path/k).exists() for k in ("terminal.json","failure.json")),
             "quality queue stopped")
    exit_file=G/"relay153/exit"
    if not exit_file.exists():
        need(q.alive(2457659,709720259),"S153 state")
        return None
    status=int(exit_file.read_text())
    need(status in (0,2) and status==int((G/"audit-exit").read_text()) and
         (G/"audit.json").stat().st_size>0,"S153 needs review")
    for folder in W/"part-000",Y/"part-007":
        need(q.read(folder/"compare.json")["non_regression"] and
             (folder/"results.sha256").is_file(),"first pair rejected")
    return exit_file.stat().st_mtime+q.HANDOFF


def fresh_slot(last,ready):
    previous=peers()
    if previous is None:
        return None
    event=gate.prev.previous_release()
    if event is None or event==last or event<previous:
        return None
    lines=(W/"queue.log").read_text().splitlines()
    if not lines or not lines[-1].startswith('{"') or not lines[-1].endswith("}"):
        return None
    if json.loads(lines[-1])["event"]!="waiting":
        return None
    dt=max(event,ready)-time.time()
    if dt>4:
        return None
    if dt>0:
        time.sleep(dt)
    when=gate.slot(last,ready)
    return when if when==event else None


def seal(owner,role):
    need(owner.name.startswith(TAGS[role]+".") and owner.resolve()==owner and
         q.read(owner/"exit_code")==0,"owner cleanup")
    sp.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=owner,check=True)
    with (HERE/(role+".evidence")).open("x") as f:
        for path in sorted(owner.rglob("*")):
            need(not path.is_symlink(),"link")
            if path.is_file():
                name=str(path.relative_to(owner))
                need("\n" not in name and chr(92) not in name,"manifest")
                f.write(sha256(path.read_bytes()).hexdigest()+"  ./"+name+"\n")
    score=json.loads(sp.check_output(PROGRAM+["audit",role,str(owner)],timeout=490))
    q.save(HERE/(role+".json"),score)
    q.log("audited",owner=owner.name,committed=score["sample"]["committed"],same=score["same_as_S26"])


def run(pin):
    owners=[]
    last=None
    ready=0
    for role,tag in TAGS.items():
        q.log("waiting",tag=tag)
        while True:
            if q.left()<4000*(2-len(owners)):
                return "insufficient-time-"+role
            need(not list(R.glob(tag+".*")),"existing owner")
            when=fresh_slot(last,ready)
            if when is None:
                time.sleep(3)
                continue
            q.verify(HERE,pin)
            if gate.prev.previous_release()!=when:
                continue
            cmd=["python3","-B",str(q.ADMIT),"--config",str(R/"YYP_LEASE_CONFIG.json"),
                 "--wait-seconds","90","tp4",tag,"--","timeout","-k","95s",
                 "2190s",*PROGRAM,"run",role]
            q.log("main",tag=tag,handoff=when)
            with (HERE/(role+".log")).open("a") as sink:
                proc=sp.run(cmd,stdout=sink,stderr=sp.STDOUT)
            roots=list(R.glob(tag+".*"))
            if proc.returncode==75 and not roots:
                time.sleep(10)
                continue
            need(proc.returncode==0 and len(roots)==1,"MAIN terminal")
            owners.append(roots[0])
            last,ready=when,time.time()+q.HANDOFF
            q.log("released",owner=roots[0].name)
            verify(pin)
            seal(roots[0],role)
            break
    for role,owner in zip(TAGS,owners):
        sp.run(["sha256sum","--quiet","-c",str(HERE/(role+".evidence"))],cwd=owner,check=True)
    op=sp.run([*PROGRAM,"compare",*owners],stdout=sp.PIPE,timeout=810)
    report=json.loads(op.stdout)
    ok=report["same_order_observed_state_pass"]
    need(op.returncode==(0 if ok else 2),"comparison status")
    q.save(HERE/"compare.json",report)
    return "observed-match" if ok else "observed-difference"


if __name__=="__main__":
    os.umask(0o077)
    action,pin=sys.argv[1:]
    verify(pin)
    if action=="preflight":
        q.log("preflight",remaining=int(q.left()),prior=peers())
    else:
        need(action=="start","action")
        pid=os.getpid()
        ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19])
        q.save(HERE/"identity.json",dict(pid=pid,ticks=ticks,launch=pin))
        try:
            status=run(pin)
        except BaseException as e:
            q.save(HERE/"failure.json",dict(error=type(e).__name__,utc=time.time()))
            raise
        q.save(HERE/"terminal.json",dict(reason=status,utc=time.time()))
        q.log("terminal",reason=status)
