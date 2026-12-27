"""One gated continuation after the 64K numerical witness closes successfully."""
from pathlib import Path
import json
import os
import subprocess as sp
import sys
import time

import measure252 as m


PREVIOUS=m.q.E/"tw202-pairs.control251.5suL3Mdc"
PRE_PIN="69834ff653081ba026bd811cb68f4c2193e7334a6421065ad76324cd4b1eda88"
FOLLOW="c1435cbc0be2575f19e99e84920d55c85049be133a9b13a5a26eef2c2004bdcf"
PENDING=m.q.E/"tw252-follow-claim.json"


def wait_for_witness(window):
    prior=m.read(m.q.E/"tw251-follow-claim.json")
    m.check(prior["sha"]==FOLLOW and prior["launch"]==PRE_PIN and prior["job"]==PREVIOUS.name
            and m.digest(PREVIOUS/"serial251.py")==FOLLOW and
            m.digest(PREVIOUS/"launch.sha256")==PRE_PIN,"witness queue")
    end=time.monotonic()+4600
    term=PREVIOUS/"terminal.json"
    while not term.exists():
        m.q.live(window)
        m.check(not (PREVIOUS/"failure.json").exists() and time.monotonic()<end,"witness timeout or failure")
        try:
            ticks=int(Path(f"/proc/{prior['pid']}/stat").read_text().rsplit(")",1)[1].split()[19])
        except FileNotFoundError:
            ticks=None
        if prior["ticks"]!=ticks:
            m.check(term.is_file(),"witness stopped")
            break
        time.sleep(8)
    t=m.read(term)
    m.check(t["exact"] is True and t["result"]==m.digest(PREVIOUS/"result.json"),"no numerical clearance")
    print("verified witness closure",t["result"],flush=True)


def main(pin):
    window=m.guard(pin)
    m.check(not m.CLAIM.exists() and not m.PROOF.exists() and not (m.HERE/"queue.log").exists(),"duplicate")
    ident=dict(job=m.HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
               launch=pin,until=window["utc_stop"],reference=m.REPORT)
    m.save(PENDING,ident)
    print(json.dumps(ident),flush=True)
    wait_for_witness(window)
    m.q.live(window)
    m.guard(pin)
    sp.run([sys.executable,"-B","qualify252.py",pin],cwd=m.HERE,check=True)
    stamp=m.digest(m.PROOF)
    sp.run([*m.PROG,"check",pin,stamp],cwd=m.HERE,check=True)
    print("preflight verified",stamp,flush=True)
    m.check(not m.CLAIM.exists() and m.read(PENDING)==ident,"changed monitor")
    with (m.HERE/"queue.log").open("x") as log:
        os.dup2(log.fileno(),1)
        os.dup2(log.fileno(),2)
        os.execv(sys.executable,[*m.PROG,"collect",pin,stamp])


if __name__=="__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
