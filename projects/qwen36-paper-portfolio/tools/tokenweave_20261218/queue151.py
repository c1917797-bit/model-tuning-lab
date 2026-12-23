"""Interleave independent Q32 arms with the live Q64 queue via MAIN."""
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import time

import full151 as f
import queue142 as q
import launch150 as prev
from smoke57 import need, pin

CATALOG="0f547a6bb11baa36d95ea31aa29f95648649ff99edc360b95b52dc4797cecc91"
PROGRAM=[q.PREFIX,"-B",str(q.HERE/"full151.py")]


def preflight(code):
    need(q.HERE==Path.cwd() and q.HERE.name.startswith("tw151-q32.") and
         q.D.name=="hypic-c16-v030.ij5eJbRr","scope")
    q.verify(q.HERE,code)
    q.checked(f.PEER,prev.PREVIOUS)
    pin(q.HERE/"catalog.json",CATALOG)
    c=q.read(q.HERE/"catalog.json")
    need(c["totals"]==f.TOTALS and c["source"]==f.grade.CATALOG and len(c["records"])==123,"catalog")
    need(q.read(f.PREVIOUS/"terminal.json")["reason"]=="smoke-paired","prior smoke")
    need(q.left()>0,"window")
    return c["records"]


def slot(last,ready):
    # Admit at most one Q32 arm per distinct completed Q64 handoff.
    if (f.PEER/"terminal.json").exists():
        return "peer-terminal"
    when=prev.previous_release()
    if when is None or when==last or time.time()<max(when,ready):
        return None
    if not q.alive(2414990,707452573):
        raise ValueError("peer state requires review")
    try:
        info=sp.check_output(["npu-smi","info"],text=True,timeout=20)
    except (sp.TimeoutExpired,sp.CalledProcessError):
        return None
    free=sorted(re.findall(r"No running processes found in NPU ([2345])\s",info))
    return when if free==list("2345") and prev.previous_release()==when else None


def audit(owner,folder,i,arm):
    need(owner.name.startswith(f.tag(i,arm)+".") and not owner.is_symlink() and
         q.read(owner/"exit_code")==0,"owner cleanup")
    sp.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=owner,check=True)
    with (folder/(owner.name+".evidence")).open("x") as dst:
        for path in sorted(owner.rglob("*")):
            need(not path.is_symlink(),"symlink")
            if path.is_file():
                name=str(path.relative_to(owner))
                need("\n" not in name and chr(92) not in name,"manifest")
                dst.write(sha256(path.read_bytes()).hexdigest()+"  ./"+name+"\n")
    score=q.call([*PROGRAM,"score",i,arm,owner],timeout=600)
    q.save(folder/(arm+".score.json"),score)
    q.log("scored",owner=owner.name,correct=score["correct"],tokens=score["tokens"])
    return score


def run(records,code):
    ready=0
    last=None
    for i,rec in enumerate(records):
        seconds=rec["seconds"]
        if not q.enough(q.left(),seconds,2):
            return f"remaining-budget-before-{i}"
        need(rec["index"]==i and q.call([*PROGRAM,"plan",i])==rec["plan"],"plan")
        folder=q.HERE/f"part-{i:03d}"
        folder.mkdir(mode=0o700)
        q.save(folder/"plan.json",rec)
        both=[]
        for arm in "AB":
            tag=f.tag(i,arm)
            arms=2 if arm=="A" else 1
            q.log("waiting",tag=tag,remaining=int(q.left()))
            while True:
                if not q.enough(q.left(),seconds,arms):
                    return f"remaining-budget-{i}-{arm}"
                need(not list(q.R.glob(tag+".*")),"duplicate owner")
                when=slot(last,ready)
                if when=="peer-terminal":
                    return f"peer-terminal-{i}-{arm}"
                if when is None:
                    time.sleep(2)
                    continue
                q.verify(q.HERE,code)
                if prev.previous_release()!=when:
                    continue
                cmd=["python3","-B",str(q.ADMIT),"--config",str(q.R/"YYP_LEASE_CONFIG.json"),
                     "--wait-seconds","90","tp4",tag,"--","timeout","-k","95s",
                     str(seconds+170)+"s",*PROGRAM,"run",str(i),arm]
                q.log("main",tag=tag,handoff=when)
                with (folder/(arm+".log")).open("a") as sink:
                    proc=sp.run(cmd,stdout=sink,stderr=sp.STDOUT)
                owners=list(q.R.glob(tag+".*"))
                if proc.returncode==75 and not owners:
                    time.sleep(10)
                    continue
                need(proc.returncode==0 and len(owners)==1,"MAIN terminal")
                ready=time.time()+q.HANDOFF
                last=when
                q.log("released",owner=owners[0].name)
                q.verify(q.HERE,code)
                both.append(audit(owners[0],folder,i,arm))
                break
        pair=f.compare(*both,i,rec["plan"]["spec"])
        q.save(folder/"compare.json",pair)
        with (folder/"results.sha256").open("x") as dst:
            for p in sorted(folder.iterdir()):
                if p.name!="results.sha256":
                    dst.write(sha256(p.read_bytes()).hexdigest()+"  "+p.name+"\n")
        q.log("compared",result=pair)
        if not pair["non_regression"]:
            return f"regression-{i}"
    return "all-pairs-pending-final-audit"


if __name__=="__main__":
    os.umask(0o077)
    action,code=sys.argv[1:]
    records=preflight(code)
    if action=="preflight":
        for i in (0,11,13,122):
            need(q.call([*PROGRAM,"plan",i])==records[i]["plan"],"preflight")
        q.log("preflight",remaining=int(q.left()),peer=q.alive(2414990,707452573),count=len(records))
    else:
        need(action=="start","action")
        pid=os.getpid()
        ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19])
        q.save(q.HERE/"identity.json",dict(pid=pid,ticks=ticks,launch=code))
        try:
            status=run(records,code)
        except BaseException as e:
            q.save(q.HERE/"failure.json",dict(error=type(e).__name__,utc=time.time()))
            raise
        q.save(q.HERE/"terminal.json",dict(reason=status,utc=time.time()))
        q.log("terminal",reason=status)
