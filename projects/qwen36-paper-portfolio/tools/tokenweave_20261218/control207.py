"""Independent native witness for Q64 formal free streams. Timing and scores stay sealed."""
from pathlib import Path
import json
import os
import subprocess as sp
import sys
import tempfile
import time

import native176 as n
import queue202 as q
import response179
from plan160 import check, digest, read, save

HERE=Path(__file__).resolve().parent
X=q.E/"tw202-pairs.byqoKWRE"
PARENT="8f10598920f0bf346cca573f34c2b9045620d8bc29028e54df3954c8d74b9a24"
REPORT="6010c1af44e6a98e7e42869cda0d5c3e43b3253bbbd03aa0a824f6883e3c5f6c"
ORDER=["ctrl207-r2","ctrl207-r3","ctrl207-r1"]
PROG=[sys.executable,"-B",str(HERE/"control207.py")]


def fixed(pin):
    check(HERE.name.startswith("tw202-pairs.control207.") and HERE!=X
          and digest(X/"launch.sha256")==PARENT and digest(X/"report64.json")==REPORT,"formal source")
    return q.guard(pin)


def pair(key):
    check(key in ORDER,"key")
    r=int(key[-1])
    t=n.score.context(q.D,64)
    t.unified=True
    plan=q.runner.client.qualification(t,q.PLAN,q.Q/"proof64.json",q.PROOFS[64])
    rec=read(X/"report64.json")
    rows=[]
    for slot,item in zip(plan["slots"][2*r-2:2*r],rec["pairs"][r-1],strict=True):
        owner=q.owner(slot["key"])
        actual,_=q.runner.inspect(t,plan,slot,owner,q.PROOFS[64])
        check(actual==item and item["round"]==r,"timing arm")
        path=owner/("native" if slot["arm"]=="A" else "candidate")
        rows.append(n.order174.packets(path,64,item["receipt"]))
    a,b=rows
    check(n.order174.compare(a,b)["matched"]==rec["free_schedule"][r-1]["measured_exact"]<32,
          "transport")
    base,_=n.score.historical(t,"A")
    order=n.layout(t.h.KEYS,list(map(n.tw_wave.content,t.prompts)),b["order"])
    return t,plan,a,(digest(X/f"q64-r{r}-b.json"),order,n.capacity(path,64),b,dict(native=base["owner"]))


def child(act,pin,key):
    t,plan,a,src=pair(key)
    _,stamp=n.lease.bound(t.d.parent,q.E)
    n.label=lambda k:"tw-"+key
    if act=="check":
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp)/"native"
            root.mkdir()
            spec,_=n.entry(t,plan,root,12345,pin,stamp,src,True)
            save(HERE/(key+".plan.json"),dict(key=key,source=src[0],order=spec["order_hash"],pool=src[2],
                                              formal=False,report=REPORT))
        return
    check(read(HERE/(key+".plan.json"))==dict(key=key,source=src[0],order=n.tag(src[1]),pool=src[2],
                                              formal=False,report=REPORT),"preflight")
    if act=="run":
        return n.serve(t,plan,pin,stamp,src)
    check(act=="audit","action")
    rec=n.audit(t,plan,pin,stamp,src)
    c=n.order174.packets(q.E/rec["owner"]/"native",64,rec["client"])
    three=response179.compare(a,src[3],c)
    check(three["release_vs_control"]==rec["comparison"]["matched"]
          and three["same_geometry"]==rec["same_frames"],"replay")
    print(json.dumps(dict(rec,three=three,key=key,formal_report=REPORT),sort_keys=True,allow_nan=False))


def schedule(pin,w):
    # Reuse the unchanged admission policy in this isolated copy only.
    q.PROGRAM=PROG
    check(not any(list(q.E.glob("tw-"+key+".*")) for key in ORDER),"duplicate")
    q.log("await_formal",report=REPORT)
    while not (X/"terminal.json").is_file():
        check(not (X/"failure.json").exists(),"formal interrupted")
        q.live(w)
        time.sleep(15)
    check(read(X/"terminal.json")["reports"]==[digest(X/"report32.json"),REPORT],"timing closure")
    trial=q.L/"tw206-burst.tFuKXmUD"
    check(digest(trial/"launch.sha256")=="3720efa5415d0cc4a3e105c9cf7e647496cb9f950b07c57280cca302d30de98a","trial binding")
    q.log("await_trial",previous=trial.name)
    while not (trial/"terminal.json").is_file():
        check(not (trial/"failure.json").exists(),"preceding diagnostic")
        q.live(w)
        time.sleep(15)
    check(read(trial/"terminal.json")==dict(formal=False,lossless=False),"trial closure")
    prev=q.handoff()
    for key in ORDER:
        fixed(pin)
        prev=q.take(pin,w,64,key,prev)
        raw=sp.check_output([*PROG,"audit",pin,"64",key],cwd=HERE,timeout=420)
        info=json.loads(raw)
        save(HERE/(key+".audit.json"),info)
        q.log("control_only",key=key,result=info["three"])
        if not info["three"]["response_control_exact"]:
            return "investigate"
        time.sleep(20)
    return "completed"


if __name__=="__main__":
    os.umask(0o077)
    act,pin,*args=sys.argv[1:]
    window=fixed(pin)
    if act=="watch":
        q.live(window)
        ident=dict(folder=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
                   launch=pin,report=REPORT,stop=window["utc_stop"])
        save(q.E/"tw207-claim.json",ident)
        save(HERE/"identity.json",ident)
        try:
            reason=schedule(pin,window)
            save(HERE/"terminal.json",dict(reason=reason,formal=False,lossless=False))
        except BaseException as exc:
            save(HERE/"failure.json",dict(error=str(exc)[:280]))
            raise
    else:
        k,key=args
        check(k=="64","profile")
        child(act,pin,key)
