"""Free native control with the same KV capacity as S235 B. No gate plugin."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
from unittest.mock import patch
import control230 as parent
from bound235 import dispatch
from native176 import capacity,OPTION
from queue202 import check,digest,read,save
from order174 import compare,packets


q=parent.q
HERE=parent.HERE
OLD=q.E/"tw202-pairs.bound235.mTmLt88T"
PREV="44657b4c84fc82e6955dd76fd12fa7e508a6de74a2c94a196ab96a06566ad2fe"
REPORT=q.L/"tw235-review.OSykrJBx/result.json"
PROG=[sys.executable,"-B",str(HERE/"control237.py")]
KEY="pool237-64-"+HERE.name.split(".")[-1].lower()


def prior():
    check(digest(REPORT)=="5d3ce2aaf231b2331f7217e08669263e330fb88d5ee731c4df2e87e11438aa63"
          and digest(OLD/"launch.sha256")==PREV and read(OLD/"terminal.json")["matched"]==24,"source")
    result=[]
    for arm,run in zip(("a1","a2","b1"),read(REPORT)["runs"],strict=True):
        src=OLD/f"bound235-64-{arm}-mtmlt88t.json"
        check(digest(src)==run["audit"],"source pin")
        r=read(src)
        path=q.E/r["owner"]/("native" if arm.startswith("a") else "candidate")
        check(r["tree"]==q.runner.tree(path) and capacity(path,64)==(892 if arm=="b1" else 924),"pool")
        result.append(packets(path,64,r["client"]))
    return result


def arm(act,pin):
    a,a2,b=prior()
    t,plan,slot=parent.setup(64,"a1")
    deploy=q.runner.deployment(t)
    base=deploy.materialize
    orig=parent.entry
    def override(argv):
        check(OPTION not in argv,"double override")
        return [*argv,OPTION,"892"]
    def materialize(*args):
        path,argv,env,n=base(*args)
        return path,override(argv),env,n
    def entry(*args):
        record,env=orig(*args)
        check(env==t.env and not record["slot"]["plugin_env"],"native")
        return dict(record,argv=override(record["argv"]),transport="S237-bounded-native-capacity"),env
    with patch.object(parent,"entry",entry),patch.object(deploy,"materialize",materialize), \
         patch.object(parent,"dispatch",dispatch),patch.object(parent,"name",lambda k,n:KEY):
        if act=="check":
            spec,_=entry(t,plan,slot,HERE,12345,pin,{})
            print(KEY,spec["argv"][-2:])
            return
        if act=="run":
            return parent.run(64,"a1",pin)
        check(act=="audit","action")
        result,c=parent.inspect(64,"a1",pin)
        root=q.E/result["owner"]/"native"
        check(capacity(root,64,892)==892 and result["direct"]==0,"native pool")
        widths=lambda x:sum(x["rows"][k]["widths"]==c["rows"][k]["widths"] for k in c["order"])
        print(json.dumps(dict(result,reference="capacity_only",vs_a=compare(a,c),vs_b=compare(b,c),
                              widths=[widths(a),widths(b)],starts=[x["start"]==c["start"] for x in (a,a2,b)],
                              pool=892,formal=False,lossless=False),sort_keys=True,allow_nan=False))


def main(act,pin,*args):
    check(HERE==q.HERE and HERE.name.startswith("tw202-pairs.pool237."),"scope")
    window=q.guard(pin)
    if act!="collect":
        check(act=="check" or args==("64",KEY),"job")
        return arm(act,pin)
    ident=dict(job=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
               launch=pin,until=window["utc_stop"],formal=False)
    save(q.E/"tw237-claim.json",ident)
    save(HERE/"identity.json",ident)
    try:
        q.PROGRAM=PROG
        q.take(pin,window,64,KEY,None)
        obj=json.loads(sp.check_output([*PROG,"audit",pin,"64",KEY],cwd=HERE,timeout=420))
        save(HERE/"result.json",obj)
        save(HERE/"terminal.json",dict(formal=False,lossless=False,matched=[obj["vs_a"]["matched"],obj["vs_b"]["matched"]]))
    except BaseException as e:
        save(HERE/"failure.json",dict(error=str(e)[:250]))
        raise


if __name__=="__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
