"""Out-of-sample checks of the unchanged S211 queue policy on frozen shards."""
from contextlib import ExitStack
from pathlib import Path
import json
import os
import re
import subprocess as sp
import sys
import time
from unittest.mock import patch

import trial211 as base
from trial211 import (q, r, s, u, host, batch, need, HERE, MAIN, FILL, PREV,
                      SERIAL, TOOLS, BURST, geometry, handoff, ready)

ORDER={
    (32,122):"9618f4fcaf6b5905cdc15a7a49967af43363f5427c2c6ba0b40750d2e141e4e0",
    (32,14):"0b0e602fd390a753875cf3288a51745b65f81baa8a77ac57792567dd1e453f5d",
    (32,71):"3bb1b488c1a58faf9a05f752aad76108486b4b0e7577be94d7dee1d60d6d7ed3",
    (32,116):"b2b48b64690060db4e76ecc4397f97a0a1f6f6284560f648f5cc9bb8a47d9f64",
    (64,116):"4885eb7baf863e67d9ee5d06e6198bdd47f1b6928126a57a1b6a6fdcf8be5b75",
}
ORIGIN=HERE.parent/"tw211-burst.2ZaRLL1N"
REVIEW=HERE.parent.parent/"e2e-48h-20261226T102424Z.2xVT5rEr/tw202-review.tsc8inyD/review-mmlu.json"
REVIEW_SHA="a41fd92f53ae61d8319255500497a0d25bc0eee3ff22b9ace07c1a17fb81d3be"


def tag(k,i):
    return f"tw212-q{k}-{i:03d}-"+HERE.name.split(".")[-1].lower()


def prior(k,i):
    q.pin(REVIEW,REVIEW_SHA)
    stats=q.read(REVIEW)["profiles"][str(k)]
    pin=ORDER[k,i]
    need(stats["receipts"][stats["indices"].index(i)]==pin,"MMLU reference")
    job=FILL if i<20 else host.JOB if i<=95 else MAIN
    part=job/str(k)/f"part-{i:03d}"
    q.pin(part/"results.sha256",pin)
    code=("from review200 import *; k,i=map(int,sys.argv[1:3]); job,main,h=map(Path,sys.argv[3:6]); "
          "m=read(main/'map.json'); check(catalog187.packet_digest(m)==catalog187.EXPECTED,'map'); "
          "rec=supplement(job,job.parent.parent/OLD/catalog187.JOB,m,k,i) if i<20 else "
          "p.audit(h,k,i,sys.argv[6]) if i<=95 else pair(h,main,m,k,i,False); "
          "check(rec['receipt']==sys.argv[6] and rec['frozen_lost'],'reference')")
    sp.run([q.PREFIX,"-B","-c",code,str(k),str(i),str(job),str(MAIN),str(host.JOB),pin],
           cwd=TOOLS,timeout=100,check=True)
    return part


def report(t,data,k,i,key,part):
    owner,=r.N.glob(tag(k,i)+".*")
    root=owner/"candidate"
    score=s.audit173.audit(t,data,k,owner,key)
    trace=[json.loads(line) for line in (root/"burst.jsonl").read_text().splitlines()]
    need(trace and len({e["pid"] for e in trace})==1,"activity")
    frames=geometry(root)
    need(len(frames)==len(list(batch.groups(data))),"geometry")
    matches=[]
    refs=[]
    for arm,role in (("A","native"),("B","candidate")):
        ref=q.read(part/(arm+".score.json"))
        refs.append(ref["scored"])
        home=host.OLD if i==71 or (i==14 and arm=="A") else r.N
        source=geometry(home/ref["owner"]/role)
        need([x["request"] for x in frames]==[x["request"] for x in source],"inputs")
        same=[a["prefill"]==b["prefill"] and a["gap"]==b["gap"] for a,b in zip(frames,source,strict=True)]
        pairs=list(zip(ref["scored"],score["scored"],strict=True))
        need(len(pairs)==data[5]["count"] and all(x["ordinal"]==y["ordinal"] for x,y in pairs),"order")
        matches.append(dict(arm=arm,prefill_matches=same,geometry_exact=frames==source,
          exact=sum(x["ids"]==y["ids"] for x,y in pairs),
          different=[x["ordinal"] for x,y in pairs if x["ids"]!=y["ids"]],
          frozen_lost=[x["ordinal"] for x,y in pairs if x["correct"] and not y["correct"]],
          last_lost=[x["ordinal"] for x,y in pairs if x["last"] and not y["last"]]))
    a,b=refs
    original={x["ordinal"] for x,y in zip(a,b,strict=True) if x["ids"]!=y["ids"]}
    observed=set(matches[0]["different"])
    targets={x["ordinal"] for x,y in zip(a,b,strict=True) if x["correct"] and not y["correct"]}
    need(targets and targets<=original,"loss binding")
    print(json.dumps(dict(owner=owner.name,reference=ORDER[k,i],profile=k,index=i,launch=key,
         manifest=t.q.digest(owner/"candidate.sha256"),proof=score["proof"],tokens=score["tokens"],
         second_polls=len(trace),elapsed_ns=sum(x["elapsed_ns"] for x in trace),
         attempts=sum(x["reason"]=="collect" for x in trace),added=sum(x["added"] for x in trace),
         recovered=len(original-observed),introduced=len(observed-original),
         unresolved=len(original&observed),targets_exact=sorted(targets-observed),
         versus_AB=matches,formal=False,lossless=False),sort_keys=True))


def child(stack,act,pin,k,i):
    part=prior(k,i)
    t,data=batch.setup(stack,k,i)
    plan=batch.preview(t,data)
    release,_=s.entry(t,data,k,Path("/plan/candidate"),1,host.KEY)
    plan.update(plugins=release["plugin_hashes"],wheel=u.WHEEL,release=host.KEY,mode="measure")
    if i==14:
        plan.update(baseline=t.q.digest(host.OLD/f"tw170-batch.8gufva77/{k}/part-014/results.sha256"),
                    supplement="d9228ac7b74c054b14828ada4890336bf2fc881be8951ff89000fe3dcf776b6e")
    frozen=q.read(part/"plan.json")
    if i==71:
        need(frozen["window"]==q.read(host.NEW/"window.json")["previous_window"],"prior window")
        frozen=dict(frozen,window=host.W)
    need(plan==frozen,"deployment")
    p,_=base.entry(t,data,k,Path("/plan/candidate"),1,pin)
    need(plan["argv"]==data[2].C.digest(p["argv"]) and plan["environment"]==p["base_env_sha"]
         and plan["generation"]==p["generation"] and p["common_window"]==host.W,"inputs")
    for obj,attr,fn in [(u,"entry",base.entry),(u,"tag",lambda _:tag(k,i)),(u,"BUDGET",batch.TIMEOUT),
                        (s.audit173.ranks173,"workers",s.measure)]:
        stack.enter_context(patch.object(obj,attr,fn))
    if act=="check":
        print(tag(k,i),batch.TIMEOUT,int(r.active()))
    elif act=="run":
        u.serve(t,data,k,pin)
    else:
        need(act=="audit","action")
        report(t,data,k,i,pin,part)


def watch(pin):
    ready()
    need(not list(r.N.glob("tw212-q*")),"duplicate")
    prev=handoff()
    need(prev and prev.startswith("tw209-"),"serial handoff")
    for k,i in ORDER:
        name=tag(k,i)
        prog=[q.PREFIX,"-B",str(HERE/"trial212.py")]
        q.log("waiting",tag=name,previous=prev)
        while True:
            ready()
            cur=handoff()
            if (cur is not None and (not cur or cur==prev)) or (r.CONTROL/"tp4.json").exists():
                time.sleep(4)
                continue
            need(not list(r.N.glob(name+".*")),"existing owner")
            info=sp.check_output(["npu-smi","info"],text=True,timeout=20)
            if sorted(re.findall(r"No running processes found in NPU ([2345])\s",info))!=list("2345"):
                time.sleep(4)
                continue
            q.checked(HERE,pin)
            cmd=[q.PREFIX,"-B",str(q.ADMIT),"--config",str(r.CFG),"--wait-seconds","60",
                 "tp4",name,"--","timeout","-k","95s",str(batch.TIMEOUT+170)+"s",
                 *prog,"run",pin,str(k),str(i)]
            q.log("main",tag=name,after=cur)
            with (HERE/f"run{k}-{i}.log").open("a") as sink:
                result=sp.run(cmd,cwd=r.HOME[k],stdout=sink,stderr=sp.STDOUT)
            owners=list(r.N.glob(name+".*"))
            if result.returncode==75 and not owners:
                time.sleep(8)
                continue
            need(result.returncode==0 and len(owners)==1 and q.read(owners[0]/"exit_code")==0,"terminal")
            prev=cur
            break
        q.log("released",owner=owners[0].name)
        raw=sp.check_output([*prog,"audit",pin,str(k),str(i)],cwd=r.HOME[k],timeout=300)
        rec=json.loads(raw)
        q.save(HERE/f"audit{k}-{i}.json",rec)
        q.log("diagnostic_only",profile=k,index=i,exact=rec["versus_AB"][0]["exact"],
              lost=rec["versus_AB"][0]["frozen_lost"])
        time.sleep(20)


def main(act,pin,k,i):
    need(HERE.name.startswith("tw212-burst.") and HERE.parent==host.NEW and (k,i) in ORDER,"scope")
    q.checked(HERE,pin)
    q.checked(ORIGIN,"8abf6d5a416309a372191dfa96866a6d82d26f52c23e8554e8897e022c223a6b")
    q.pin(HERE/"trial211.py","6e1a578e91398d7a358836ded9c93cb32aa36f4dfd43f6fb115b7bb45ebb1af7")
    need(q.read(ORIGIN/"terminal.json")==dict(formal=False,lossless=False),"S211")
    for profile in (32,64):
        proof=q.read(ORIGIN/f"audit{profile}.json")
        need(proof["versus_AB"][0]["exact"]==384,"prior result")
    q.pin(HERE/"site/q211_idle.py",BURST)
    q.checked(SERIAL,"ef553f7137db66527c986a39e869dc516ebb7a143ebc3e8cd546e5ff3fc1e2df")
    with ExitStack() as stack:
        host.bind(stack,PREV,k)
        if act!="watch":
            return child(stack,act,pin,k,i)
        ident=dict(folder=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
                   launch=pin,stop=host.STOP,formal=False)
        q.save(host.NEW/"tw212-claim.json",ident)
        q.save(HERE/"identity.json",ident)
        try:
            watch(pin)
            q.save(HERE/"terminal.json",dict(formal=False,lossless=False))
        except BaseException as e:
            q.save(HERE/"failure.json",dict(error=str(e)[:240]))
            raise


if __name__=="__main__":
    os.umask(0o077)
    main(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
