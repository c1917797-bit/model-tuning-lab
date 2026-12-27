"""Clean integrated wheel, diagnostic only. No timing qualification."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
from unittest.mock import patch
import control230 as parent
import stage160
import deploy183
import ranks173
from bind242 import WHEEL
from bound235 import dispatch
from native176 import capacity,OPTION
from queue202 import check,digest,read,save
from order174 import compare,packets


q=parent.q
HERE=parent.HERE
OLD=q.E/"tw202-pairs.bound235.mTmLt88T"
PREV="44657b4c84fc82e6955dd76fd12fa7e508a6de74a2c94a196ab96a06566ad2fe"
REPORT=q.L/"tw235-review.OSykrJBx/result.json"
PROG=[sys.executable,"-B",str(HERE/"control242.py")]
KEY="clean242-64-"+HERE.name.split(".")[-1].lower()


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


@parent.lru_cache(maxsize=1)
def context(k):
    t=q.score.context(q.D,k)
    t.unified=True
    plan=deploy183.convert(t,stage160.bound(t,q.PLAN))
    check(plan["release"]==WHEEL and stage160.requests(t)==plan["request"]["request_hashes"],"plan or requests")
    return t,plan


def entry(t,plan,slot,owner,port,pin,stamp):
    x,env=q.runner.entry(t,plan,slot,owner,port,None)
    check(x["qualification"] is None and x["slot"]["wheel"]["sha256"]==WHEEL
          and OPTION not in x["argv"] and env["Q38_WEAVE_MODE"]=="measure"
          and env["VLLM_PLUGINS"]==t.h.BASE+",q38_weave" and env["PYTHONPATH"]==str(HERE/"site"),"entry")
    return dict(x,main=stamp,launch=pin,diagnostic_only=True,formal=False,
                transport="bounded",release=WHEEL),env


def audit_worker(t,root):
    data=(root/"server.stdout").read_text(errors="replace")
    check("weave-stream-workspace" not in data and "weave-post-guard241" not in data
          and not list(root.glob("mem*.jsonl")),"diagnostic residue")
    proof=ranks173.workers(root,64,deploy183.files(t),"measure")
    markers=[json.loads(line.split("weave-post-guard ",1)[1])
             for line in data.splitlines() if "weave-post-guard " in line]
    check(len(markers)==4 and {row["pid"] for row in markers}==set(proof["pids"])
          and all(row["probe"]==945<<20 and row["before"]>=953<<20 and
                  row["before"]>row["during"]<row["released"] for row in markers),"post-graph receipt")
    return dict(markers=markers,pool=capacity(root,64),proof=proof)


def arm(act,pin):
    a,a2,b=prior()
    check(compare(a,a2)["matched"]==32,"native repeat")
    with patch.object(parent,"context",context),patch.object(parent,"entry",entry), \
         patch.object(parent,"dispatch",dispatch),patch.object(parent,"name",lambda k,n:KEY):
        t,plan,slot=parent.setup(64,"b1")
        if act=="check":
            check(parent.setup(64,"b1")[0] is t,"duplicate adaptation")
            spec,_=entry(t,plan,slot,HERE,12345,pin,{})
            print(KEY,spec["release"],spec["plan"])
            return
        if act=="run":
            return parent.run(64,"b1",pin)
        check(act=="audit","action")
        result,c=parent.inspect(64,"b1",pin)
        root=q.E/result["owner"]/"candidate"
        data=audit_worker(t,root)
        check(result["direct"]==data["proof"]["direct_calls"]>0,"plugin coverage")
        print(json.dumps(dict(result,**data,wheel=WHEEL,vs_a=compare(a,c),vs_b=compare(b,c),
                              widths=[sum(u["rows"][k]["widths"]==c["rows"][k]["widths"]
                                          for k in c["order"]) for u in (a,b)],
                              formal=False,lossless=False),sort_keys=True,allow_nan=False))


def main(act,pin,*args):
    check(HERE==q.HERE and HERE.name.startswith("tw202-pairs.clean242."),"scope")
    window=q.guard(pin)
    if act!="collect":
        check(act=="check" or args==("64",KEY),"job")
        return arm(act,pin)
    ident=dict(job=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
               launch=pin,until=window["utc_stop"],formal=False)
    save(q.E/"tw242b-claim.json",ident)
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
