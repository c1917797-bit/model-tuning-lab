"""Independent BS32 release, alternate HTTP transport only. No timing qualification."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time
from unittest.mock import patch

import control230 as parent
from control242 import q,HERE,context,check,digest,read,save,WHEEL,audit_worker,deploy183
from overlap267 import dispatch,verify
import order174


REF=q.E/"tw202-pairs.clean242.dMtgvpdb"
PIN="cdb070deeebf2c5fa00acd7d6c000d577d47be257230a5a2210d7fa6a3f3ed15"
TEST=q.L/"tw267-wire.B5sTNscQ"
AUDIT="b3f38bd88462ce400d97a1d9cdb0d33e97a3021e26f5afd381740482b2ebf07a"
QA=q.L/"tw264-release.I8CVvndZ"
PROGRAM=[sys.executable,"-B",str(HERE/"control268.py")]
CLAIM=q.E/"tw268-claim.json"
ARMS=("a1","a2","b1")
LIMITS=(32,64)


def bind():
    check(digest(TEST/"evidence.sha256")==AUDIT and digest(REF/"launch.sha256")==PIN,"sources")
    for f in ("evidence.sha256","launch.sha256"):
        sp.run(["sha256sum","--quiet","-c",f],cwd=TEST,check=True)
    check(digest(TEST/"overlap267.py")==digest(HERE/"overlap267.py")
          and digest(TEST/"burst230.py")==digest(HERE/"burst230.py"),"wire")
    for item in (REF/"launch.sha256").read_text().splitlines():
        h,n=item.split("  ")
        if n.endswith((".py",".whl")) or n.startswith("site/"):
            check(digest(HERE/n)==h,"base "+n)
    for k in LIMITS:
        results=read(TEST/"result.json")[str(k)]
        check(results["eligible"] and len(results["runs"])==12,"wire qualification")
        for j,r in enumerate(results["runs"]):
            path=TEST/f"wire-{k}-{j:02}.json"
            check(digest(path)==r["sha256"],"record")
            v=read(path)
            check(verify(v["traces"],list(range(32)),v["receipts"],v["release"])==r["write_ns"]
                  and [x["rank"] for x in v["receipts"]]==list(range(32)) and
                  min(x["complete"] for x in v["receipts"])>max(x["start"] for x in v["receipts"]),
                  "coverage and order")


def name(k,arm):
    check(k in LIMITS and arm in ARMS,"slot")
    return f"wire268-{k}-{arm}-"+HERE.name.split(".")[-1].lower()


def entry(t,plan,slot,owner,port,pin,stamp):
    x,env=parent.runner.entry(t,plan,slot,owner,port,None)
    check(not x["profiling"] and "--num-gpu-blocks-override" not in x["argv"],"server")
    if slot["arm"]=="A":
        check(not slot["plugin_env"] and env==t.env and "q38_weave" not in env["VLLM_PLUGINS"],"native")
    else:
        check(env["VLLM_PLUGINS"]==t.h.BASE+",q38_weave" and env["Q38_WEAVE_MODE"]=="measure"
              and env["PYTHONPATH"]==str(HERE/"site") and x["slot"]["wheel"]["sha256"]==WHEEL,"wheel")
    return dict(x,transport="overlap267",main=stamp,launch=pin,diagnostic_only=True,
                formal=False,release=WHEEL if slot["arm"]=="B" else None),env


def inspect(k,arm,pin):
    rec,stream=parent.inspect(k,arm,pin)
    home=q.owner(name(k,arm))/("native" if arm.startswith("a") else "candidate")
    rec["dispatch"]=digest(home/"dispatch.json")
    rows=read(home/"dispatch.json")
    rec["last_prefix_ns"]=max(x["prefix"] for x in rows)
    rec["first_suffix_ns"]=min(x["suffix"] for x in rows)
    if k==64:
        rec["pool"]=parent_pool(home,k)
    if arm=="b1":
        t,_=context(k)
        proof=(audit_worker(t,home)["proof"] if k==64 else
               deploy183.ranks173.workers(home,k,deploy183.files(t),"measure"))
        check(proof["direct_calls"]==rec["direct"]>0,"plugin coverage")
        rec["workers"]=proof["pids"]
    return rec,stream


def parent_pool(home,k):
    from native176 import capacity
    return capacity(home,k)


def audit(k,arm,pin):
    rec,x=inspect(k,arm,pin)
    if arm!="a1":
        first,base=inspect(k,"a1",pin)
        check(first==read(HERE/(name(k,"a1")+".json")) and first["owner"]!=rec["owner"],"fixed reference")
        rec["comparison"]=order174.compare(base,x)
        rec["all_packets"]=all(base["rows"][key]["widths"]==x["rows"][key]["widths"] for key in x["order"])
    print(json.dumps(rec,sort_keys=True,allow_nan=False))


def eligible(r):
    k=r["profile"]
    if k not in LIMITS or r["apc"]!=(32*16128 if k==32 else 0) or (k==64 and r["pool"]!=924):
        return False
    if r["arm"]=="a1":
        return True
    c=r["comparison"]
    return (c["matched"]==32 and r["all_packets"] and c["same_http_rank"]==32 and
            c["first_geometry_delta"] is None)


def collect(pin,w):
    check(not CLAIM.exists() and not list(q.E.glob("tw-wire268-*")),"unique")
    ident=dict(job=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
               launch=pin,until=w["utc_stop"],formal=False)
    save(CLAIM,ident)
    save(HERE/"identity.json",ident)
    q.PROGRAM=PROGRAM
    try:
        check(digest(QA/"launch.sha256")=="b01ea31ddaa10d72477fe8bbe876417a7531cbeba5d3e35349b4e9b914884af9"
              and read(QA/"identity.json")==read(q.L/"tw264-claim.json"),"quality identity")
        q.log("quality_first",owner=QA.name)
        while not (QA/"terminal.json").is_file():
            q.live(w)
            check(not (QA/"failure.json").exists(),"check S264 recovery")
            ident=read(QA/"identity.json")
            fields=Path("/proc",str(ident["pid"]),"stat").read_text().rsplit(")",1)[1].split()
            check(fields[0] not in ("Z","X") and int(fields[19])==ident["ticks"],"QA process")
            time.sleep(8)
        check(read(QA/"terminal.json")==dict(formal=False,lossless=False,completed=[17,116]),"complete QA")
        outcome={}
        for k in LIMITS:
            for arm in ARMS:
                key=name(k,arm)
                q.take(pin,w,k,key,None)
                out=json.loads(sp.check_output([*PROGRAM,"audit",pin,str(k),key],cwd=HERE,timeout=430))
                save(HERE/(key+".json"),out)
                stable=eligible(out)
                result=dict(arm=arm,matched=out.get("comparison",{}).get("matched"),stable=stable)
                q.log("diagnostic",profile=k,**result)
                outcome[str(k)]=result
                time.sleep(20)
                if not stable:
                    break
        save(HERE/"terminal.json",dict(outcome=outcome,formal=False,lossless=False))
    except BaseException as e:
        save(HERE/"failure.json",dict(error=str(e)[:250]))
        raise


def main(act,pin,*args):
    check(HERE==Path.cwd()==q.HERE and HERE.name.startswith("tw202-pairs.wire268."),"scope")
    window=q.guard(pin)
    bind()
    with ExitStack() as stack:
        for key,value in dict(name=name,context=context,entry=entry,dispatch=dispatch,verify=verify).items():
            stack.enter_context(patch.object(parent,key,value))
        if act=="check":
            for k in LIMITS:
                for arm in ARMS:
                    t,plan,slot=parent.setup(k,arm)
                    entry(t,plan,slot,HERE,12345,pin,{})
                    print(name(k,arm),slot["key"],q.live(window))
            return
        if act=="collect":
            return collect(pin,window)
        check(act in ("run","audit") and len(args)==2,"command")
        k=int(args[0])
        arm,=[a for a in ARMS if name(k,a)==args[1]]
        (parent.run if act=="run" else audit)(k,arm,pin)


if __name__=="__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
