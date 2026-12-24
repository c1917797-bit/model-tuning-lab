"""Drain only our completed C1 queue, never a service, MAIN or another owner."""
import json
import os
from pathlib import Path
import signal
import time
from batch170 import r,q,need

PREV=r.N/"tw168-restore.Hqlq5t7Z"
ID=dict(pid=2598326,ticks=716235866,launch="bfda2cd7b5f03e52ea3aede88f39478eb90641204c2e9f099e8324d7028ffbce")
P=Path("/proc")/str(ID["pid"])


def verify():
    need(q.read(PREV/"identity.json")==ID and not (PREV/"failure.json").exists()
         and not (PREV/"terminal.json").exists(),"predecessor outcome")
    q.checked(PREV,ID["launch"])
    need(q.alive(ID["pid"],ID["ticks"]) and P.stat().st_uid==os.getuid()
         and (P/"cwd").resolve()==r.HOME[32],"predecessor PID")
    args=(P/"cmdline").read_bytes().decode().rstrip("\0").split("\0")
    need(args==[q.PREFIX,"-B",str(PREV/"resume168.py"),ID["launch"]],"different command")


def safe():
    need(not (r.N/"32/part-017").exists() and not list(r.N.glob("tw151-c017a.*")),"advanced")
    for k in (32,64):
        f=r.N/str(k)/"part-016"
        need((f/"results.sha256").is_file() and q.read(f/"compare.json")["non_regression"],"pending pair")
        for a in "AB":
            item=q.read(f/(a+".score.json"))
            name=item["owner"]
            need(name.startswith(r.tag(k,16,a)+".") and q.read(r.N/name/"exit_code")==0,"active owner")


def children_idle():
    for pid in (P/f"task/{ID['pid']}/children").read_text().split():
        child=Path("/proc")/pid
        try:
            if (child/"stat").read_text().rsplit(")",1)[1].split()[0] in ("X","Z"):
                continue
            args=(child/"cmdline").read_bytes().rstrip(b"\x00").split(b"\x00")
            need(args==[b"npu-smi",b"info"] or
                 (len(args)==8 and args[:4]==[q.PREFIX.encode(),b"-B",os.fsencode(r.N/"renew164.py"),b"check"]
                  and args[-3:]==[b"32",b"17",b"A"]),"not an idle precheck")
            return False
        except FileNotFoundError:
            continue
    return True


def drain(base):
    verify()
    sentinel=r.N/"64/part-016/results.sha256"
    q.log("await_c1",predecessor=ID)
    while not sentinel.exists():
        need(q.alive(ID["pid"],ID["ticks"]) and r.active()>5000,"C1 no longer running")
        time.sleep(0.25 if (r.N/"64/part-016/B.log").exists() else 3)
    # Wait until both the manifest and the comparison are fully written.
    while '"event": "paired"' not in (PREV/"queue.log").read_text().splitlines()[-1] and           "tw151-c017a" not in (PREV/"queue.log").read_text().splitlines()[-1]:
        need(q.alive(ID["pid"],ID["ticks"]) and not (r.N/"32/part-017").exists(),"no handoff")
        time.sleep(.025)
    safe()
    verify()
    fd=os.pidfd_open(ID["pid"])
    stopped=False
    def send(sig):
        signal.pidfd_send_signal(fd,sig)
    try:
        verify()
        safe()
        send(signal.SIGSTOP)
        stopped=True
        for _ in range(50):
            if (P/"stat").read_text().rsplit(")",1)[1].split()[0]=="T":
                break
            time.sleep(.01)
        need((P/"stat").read_text().rsplit(")",1)[1].split()[0]=="T","pause")
        verify()
        safe()
        for _ in range(400):
            if children_idle():
                break
            time.sleep(.05)
        need(children_idle(),"child still running")
        for k in (32,64):
            f=r.N/str(k)/"part-016"
            r.sp.run(["sha256sum","--quiet","-c","results.sha256"],cwd=f,check=True)
        verify()
        safe()
        need(children_idle(),"not idle")
        # No model or admission child remains. Retire this idle scheduler alone.
        send(signal.SIGTERM)
    finally:
        if stopped:
            send(signal.SIGCONT)
        os.close(fd)
    for _ in range(100):
        if not q.alive(ID["pid"],ID["ticks"]):
            break
        time.sleep(.05)
    need(not q.alive(ID["pid"],ID["ticks"]),"prior scheduler")
    q.save(base/"drained.json",dict(utc=time.time(),previous=ID,through=16,active_children=0))
    q.log("c1_drained",through=16)
