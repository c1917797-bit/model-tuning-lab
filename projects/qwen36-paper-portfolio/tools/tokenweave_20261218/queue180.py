"""Resume after the verified 896-row paired prefix. Never issue S170 work."""
from pathlib import Path
import os
import subprocess as sp
import sys
import time
from unittest.mock import patch
from release180 import HERE,guard,batch,tag,r,q,need,u,old


def prefix():
    sp.run(["sha256sum","--quiet","-c",str(HERE/"prefix.sha256")],cwd=u.BASE,check=True)
    for k in (32,64):
        cursor=1483
        for i in (13,14,17):
            path=u.BASE/str(k)/f"part-{i:03d}"
            sp.run(["sha256sum","--quiet","-c","results.sha256"],cwd=path,check=True)
            a,b=[q.read(path/(arm+".score.json")) for arm in "AB"]
            comp=old.compare(a,b)
            need(comp==q.read(path/"compare.json") and comp["non_regression"] and
                 comp["profile"]==k and comp["index"]==i and a["spec"]["first_ordinal"]==cursor,"prefix")
            cursor+=comp["count"]
        need(cursor==2379,"coverage")


def schedule(key):
    guard(key)
    prefix()
    r.check(batch.CODE,32)
    need(r.active()>7200 and not list(r.N.glob("tw180-q*")),"new run")
    ready={32:0,64:0}
    for i,stop in batch.ranges():
        if i<20:
            continue
        if not old.enough(r.active()-2*(batch.TIMEOUT+750+q.HANDOFF),"A"):
            return "remaining-budget"
        regress=[]
        for a in "AB":
            for k in (32,64):
                guard(key)
                nxt=old.arm(key,k,i,a,ready[k])
                if nxt is None:
                    return f"remaining-budget-{k}-{i}-{a}"
                ready[k]=nxt
                if a=="B" and not old.seal(k,i):
                    regress.append(k)
        if regress:
            return f"regression-{i}-{regress}"
    return "remaining-catalog-complete"


if __name__=="__main__":
    os.umask(0o077)
    key=sys.argv[1]
    guard(key)
    ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19])
    q.save(HERE/"identity.json",dict(pid=os.getpid(),ticks=ticks,launch=key))
    try:
        # Keep the original scheduler's checks and scoring, isolate the new output tree.
        with patch.object(old,"PROG",[q.PREFIX,"-B",str(HERE/"release180.py")]), \
             patch.object(batch,"tag",tag):
            with patch.object(old,"BASE",HERE):
                reason=schedule(key)
    except BaseException as exc:
        q.save(HERE/"failure.json",dict(error=type(exc).__name__,utc=time.time()))
        raise
    q.save(HERE/"terminal.json",dict(reason=reason,utc=time.time()))
    q.log("terminal",reason=reason)
