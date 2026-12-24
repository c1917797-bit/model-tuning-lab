"""S164 continuation. Preserve original failures, complete both B arms before advancing."""
from datetime import datetime
import os
from pathlib import Path
import subprocess as sp
import sys
import time
from unittest.mock import patch

from score168 import r,q,need,pin,CODE,HERE,guard


def resume(key):
    guard(key)
    need(r.first()=={32:15,64:15},"old end")
    r.check(CODE,32)
    pin(r.N/"32/part-015/A.score.json","bc7102948e059c416c93fe1d010a215f02c751509dc42c10417e4f7a0fbeff0e")
    invoke0=r.invoke
    def invoke(code,k,i,a,action):
        if k==64 and action=="score":
            return [q.PREFIX,"-B",str(HERE/"score168.py"),key,str(i),a]
        return invoke0(code,k,i,a,action)
    ready={}
    for k in (32,64):
        owner,=r.N.glob(r.tag(k,15,"A")+".*")
        folder=r.N/str(k)/"part-015"
        need(q.read(owner/"exit_code")==0 and not list(r.N.glob(r.tag(k,15,"B")+".*")),"existing owners")
        sp.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=owner,check=True)
        ready[k]=datetime.fromisoformat((owner/"ended_target_clock").read_text().strip()).timestamp()+q.HANDOFF+5
        a=q.read(folder/"A.score.json")
        need(a["owner"]==owner.name and a["arm"]=="A" and len(a["scored"])==128,"A receipt")
    def start():
        for k in (32,64):
            p=r.N/str(k)/"part-015"
            sp.run(["sha256sum","--quiet","-c","results.sha256"],cwd=p,check=True)
            need(q.read(p/"compare.json")["non_regression"],"pair")
        return {32:16,64:16}
    with patch.object(r,"invoke",invoke):
        for k in (32,64):
            rec=q.read(r.N/str(k)/"catalog.json")["records"][15]
            if r.arm(CODE,k,15,"B",rec,ready[k]) is None:
                return f"budget-before-{k}-15-B"
            if not r.seal(k,15,rec):
                return f"regression-{k}-15"
        with patch.object(r,"first",start):
            return r.schedule(CODE)


if __name__=="__main__":
    os.umask(0o077)
    key=sys.argv[1]
    guard(key)
    ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19])
    q.save(HERE/"identity.json",dict(pid=os.getpid(),ticks=ticks,launch=key))
    try:
        reason=resume(key)
    except BaseException as exc:
        q.save(HERE/"failure.json",dict(error=type(exc).__name__,utc=time.time()))
        raise
    q.save(HERE/"terminal.json",dict(reason=reason,utc=time.time()))
    q.log("terminal",reason=reason)
