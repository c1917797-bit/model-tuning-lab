"""Finish the omitted 32K arms against the sealed first unmodified service."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time
from unittest.mock import patch

import control268 as base
from control268 import q,HERE,check,save,digest,read,order174,eligible

OLD=q.E/"tw202-pairs.wire268.PwZ9pxVN"
OPIN="fefd04e9abbdf527bf5c305feb07f1437aa5b26a60d786a10059541628ea48d4"
KEY="wire268-32-a1-pwz9pxvn"
SHA="697fe4e7752493d873595aa5feddd05f7c05c05f71eef7294bcb7dc7b9db9f41"
SCORE="959d09c9ca8ae4d050361601377616771bdaf6ad729305fa4689a7aa49464c9b"
PROGRAM=[sys.executable,"-B",str(HERE/"resume270.py")]
CLAIM=q.E/"tw270-claim.json"
ARMS=("a2","b1")


def name(k,arm):
    check(k==32 and arm in ARMS,"only missing 32K arms")
    return f"wire270-{k}-{arm}-"+HERE.name.split(".")[-1].lower()


def fixed():
    record=OLD/(KEY+".json")
    check(digest(OLD/"launch.sha256")==OPIN and digest(record)==SHA and
          digest(HERE/"score157.py")==SCORE,"sealed native")
    for item in (OLD/"launch.sha256").read_text().splitlines():
        h,n=item.split("  ")
        if n!="control268.py":
            check(digest(HERE/n)==h,"unchanged runner "+n)
    raw=sp.check_output([sys.executable,"-B",str(OLD/"control268.py"),"audit",OPIN,"32",KEY],
                        cwd=OLD,timeout=420)
    check(raw==record.read_bytes(),"native readback")
    r=json.loads(raw)
    check(r["launch"]==OPIN and r["profile"]==32 and r["arm"]=="a1" and r["direct"]==0 and
          r["apc"]==516096 and eligible(r),"native profile")
    return r,order174.packets(q.E/r["owner"]/"native",32,r["client"])


def audit(arm,pin):
    with patch.object(base,"name",name):
        r,x=base.inspect(32,arm,pin)
    first,ref=fixed()
    check(r["owner"]!=first["owner"],"independent service")
    r["reference"]=dict(owner=first["owner"],sha256=SHA)
    r["comparison"]=order174.compare(ref,x)
    r["all_packets"]=all(ref["rows"][key]["widths"]==x["rows"][key]["widths"] for key in x["order"])
    print(json.dumps(r,sort_keys=True,allow_nan=False))


def collect(pin,w):
    check(not CLAIM.exists() and not list(q.E.glob("tw-wire270-*")),"unique")
    q.live(w)
    first,_=fixed()
    ident=dict(job=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
               launch=pin,until=w["utc_stop"],formal=False,reference=SHA)
    save(CLAIM,ident)
    save(HERE/"identity.json",ident)
    q.PROGRAM=PROGRAM
    q.log("reuse",owner=first["owner"],apc=first["apc"])
    try:
        outcome={}
        for arm in ARMS:
            key=name(32,arm)
            q.take(pin,w,32,key,None)
            out=json.loads(sp.check_output([*PROGRAM,"audit",pin,"32",key],cwd=HERE,timeout=430))
            save(HERE/(key+".json"),out)
            result=dict(matched=out["comparison"]["matched"],stable=eligible(out))
            q.log("diagnostic",profile=32,arm=arm,**result)
            outcome[arm]=result
            if not result["stable"]:
                break
            if arm!="b1":
                time.sleep(20)
        save(HERE/"terminal.json",dict(outcome=outcome,formal=False,lossless=False))
    except BaseException as e:
        save(HERE/"failure.json",dict(error=str(e)[:250]))
        raise


def main(act,pin,*args):
    check(HERE==Path.cwd()==q.HERE and HERE.name.startswith("tw202-pairs.wire270."),"scope")
    window=q.guard(pin)
    base.bind()
    with ExitStack() as stack:
        for key,value in dict(name=name,context=base.context,entry=base.entry,
                              dispatch=base.dispatch,verify=base.verify).items():
            stack.enter_context(patch.object(base.parent,key,value))
        if act=="check":
            print(fixed()[0]["owner"])
            for arm in ARMS:
                t,plan,slot=base.parent.setup(32,arm)
                base.entry(t,plan,slot,HERE,12345,pin,{})
                print(name(32,arm),slot["key"],q.live(window))
            return
        if act=="collect":
            return collect(pin,window)
        check(act in ("run","audit") and len(args)==2 and args[0]=="32","command")
        arm,=[a for a in ARMS if name(32,a)==args[1]]
        if act=="run":
            return base.parent.run(32,arm,pin)
        audit(arm,pin)


if __name__=="__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
