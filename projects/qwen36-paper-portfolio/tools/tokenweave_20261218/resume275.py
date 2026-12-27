"""Read the closed S270 A2 service, then launch only the absent B1."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import resume270 as r
from resume270 import q,HERE,check,save,digest,read,eligible


PREVIOUS=q.E/"tw202-pairs.wire270.lqPwbyCN"
PIN="2b82dfe334444e5dbedcb39e500eb52c0195cc05b3b5789b46a75ac53da7b3a0"
CLAIM=q.E/"tw275-claim.json"
FAILURE="69d6603f761f60560a10b8a9bfcb4928a651e825e672677e821f240b56892f8f"
OWNER="tw-wire270-32-a2-lqpwbycn.GER1h81c"
TREE="03f56ecc5e6ed694ece16978095a38d4d5b044d46e35b7445ec01a191a64f0ac"
CODE="""import resume270 as r,sys
from unittest.mock import patch
with patch.object(r.base,'name',r.name):
    r.main("audit",sys.argv[1],"32",r.name(32,"a2"))
"""


def reopen():
    check(digest(PREVIOUS/"launch.sha256")==PIN and
          digest(PREVIOUS/"failure.json")==FAILURE and
          read(PREVIOUS/"identity.json")==read(q.E/"tw270-claim.json") and
          digest(q.E/OWNER/"SHA256SUMS")=="483828ab93c1411fec1974c8c4feaa6f4c37af8b7709363d7a2306f2bb1a9e0c",
          "recovery source")
    for item in (PREVIOUS/"launch.sha256").read_text().splitlines():
        h,n=item.split("  ")
        check(digest(PREVIOUS/n)==h,"prior launch")
        if n!="resume270.py":
            check(digest(HERE/n)==h,"same deployment")
    old=(PREVIOUS/"resume270.py").read_text()
    check(old.count("    r,x=base.inspect(32,arm,pin)")==1 and
          old.replace("    r,x=base.inspect(32,arm,pin)",
                      "    with patch.object(base,\"name\",name):\n        r,x=base.inspect(32,arm,pin)")
          ==(HERE/"resume270.py").read_text(),"audit-only change")
    a=json.loads(sp.check_output([sys.executable,"-B","-c",CODE,PIN],cwd=PREVIOUS,timeout=430))
    check(a["arm"]=="a2" and a["owner"]==OWNER and a["tree"]==TREE and a["launch"]==PIN
          and a["reference"]["sha256"]==r.SHA and eligible(a),"native repeat")
    return a


def main(act,pin):
    check(HERE==Path.cwd() and HERE!=PREVIOUS and HERE.name.startswith("tw202-pairs.wire270."),"scope")
    w=q.guard(pin)
    a=reopen()
    if act=="check":
        print(a["owner"],a["comparison"])
        return r.main("check",pin)
    if act=="native":
        print(json.dumps(a,sort_keys=True,allow_nan=False))
        return
    check(act=="collect" and not CLAIM.exists() and not list(q.E.glob("tw-wire270-32-b1-*")),"unique")
    q.live(w)
    ident=dict(job=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
               launch=pin,until=w["utc_stop"],formal=False,reference=r.SHA)
    save(CLAIM,ident)
    save(HERE/"identity.json",ident)
    q.PROGRAM=r.PROGRAM
    try:
        save(HERE/"reopened.json",a)
        q.log("reopened",owner=OWNER,matched=a["comparison"]["matched"])
        key=r.name(32,"b1")
        q.take(pin,w,32,key,None)
        b=json.loads(sp.check_output([*r.PROGRAM,"audit",pin,"32",key],cwd=HERE,timeout=430))
        save(HERE/(key+".json"),b)
        q.log("diagnostic",matched=b["comparison"]["matched"],stable=eligible(b))
        save(HERE/"terminal.json",dict(formal=False,lossless=False,stable=eligible(b)))
    except BaseException as e:
        save(HERE/"failure.json",dict(error=str(e)[:250]))
        raise


if __name__=="__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
