"""64K native repeatability, then one free plugin comparison if stable."""
from contextlib import ExitStack
from unittest.mock import patch
import os
import sys
import control230 as parent
from split234 import dispatch, verify
from queue202 import check,digest,read

HERE=parent.HERE
q=parent.q
PRIOR=q.E/"tw202-pairs.ingress230.oK3c2ldf"
PIN="212cb7970fde5acc207c5cd1defc5ddaad9803a8630bf12d6967c5a76103211d"
PROGRAM=[sys.executable,"-B",str(HERE/"control234.py")]


def name(k,arm):
    check(k==64 and arm in ("a1","a2","b1"),"trial")
    return "split234-64-"+arm+"-"+HERE.name.split(".")[-1].lower()


def main(act,pin,*args):
    check(HERE==q.HERE and HERE.name.startswith("tw202-pairs.split234.")
          and digest(parent.REF/"launch.sha256")==parent.PARENT
          and digest(PRIOR/"launch.sha256")==PIN and
          read(PRIOR/"terminal.json")["outcome"]["64"]=={"last":"a2","matched":5},"scope")
    window=q.guard(pin)
    with ExitStack() as stack:
        entry=parent.entry
        def record(*a):
            x,env=entry(*a)
            return dict(x,transport="S234-split-final-byte"),env
        for key,value in dict(name=name,entry=record,dispatch=dispatch,verify=verify,PROG=PROGRAM).items():
            stack.enter_context(patch.object(parent,key,value))
        if act=="check":
            for arm in ("a1","a2","b1"):
                _,_,slot=parent.setup(64,arm)
                print(name(64,arm),slot["key"],q.live(window))
            return
        if act=="collect":
            return collect(pin,window)
        check(act in ("run","audit") and len(args)==2 and args[0]=="64","action")
        arm,=[a for a in ("a1","a2","b1") if name(64,a)==args[1]]
        (parent.run if act=="run" else parent.audit)(64,arm,pin)


def collect(pin,w):
    import json
    from pathlib import Path
    import subprocess as sp
    import time
    check(not list(q.E.glob("tw-split234-*")),"duplicate")
    ident=dict(job=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
               launch=pin,until=w["utc_stop"],formal=False)
    q.save(q.E/"tw234-claim.json",ident)
    q.save(HERE/"identity.json",ident)
    q.PROGRAM=PROGRAM
    try:
        for arm in ("a1","a2","b1"):
            key=name(64,arm)
            q.take(pin,w,64,key,None)
            x=json.loads(sp.check_output([*PROGRAM,"audit",pin,"64",key],cwd=HERE,timeout=420))
            q.save(HERE/(key+".json"),x)
            same=x.get("comparison",{}).get("matched")
            stable=arm!="a1" and same==32 and x["all_packets"] and x["comparison"]["same_http_rank"]==32
            q.log("diagnostic",profile=64,arm=arm,matched=same,stable=stable)
            if (arm=="a2" and not stable) or arm=="b1":
                break
            time.sleep(20)
        q.save(HERE/"terminal.json",dict(last=arm,matched=same,stable=stable,formal=False,lossless=False))
    except BaseException as e:
        q.save(HERE/"failure.json",dict(error=str(e)[:250]))
        raise


if __name__=="__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
