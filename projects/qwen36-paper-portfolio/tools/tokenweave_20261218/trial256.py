"""One predeclared free-scheduling B diagnostic, with the original 32K MMLU scorer."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import time
from unittest.mock import patch

import trial212 as prior
from trial212 import base, q, r, s, u, host, batch, need, HERE, PREV, ready, geometry


REF=HERE.parent/"tw229-place.SKKQs4KD"
PIN="614fb1d2ab1515c48c6212837cbf61ca2bc70f47ce5aa81c8dc63c830bf56943"
PROG=[q.PREFIX,"-B",str(HERE/"trial256.py")]
STAGES=(122,71)
CLAIM=HERE.parent/"tw256-claim.json"


def name(k,i):
    need(k==32 and i in STAGES, "arm")
    return f"tw256-q32-{i:03d}-"+HERE.name.split(".")[-1].lower()


def entry(t,data,k,root,port,key):
    p,env=s.entry(t,data,k,root,port,key)
    extra=dict(PYTHONPATH=str(HERE/"site")+os.pathsep+str(u.SITE),
               VLLM_PLUGINS=env["VLLM_PLUGINS"]+",q256_fifo",Q256_TRACE=str(root/"fifo.jsonl"))
    env.update(extra)
    p["plugin_env"].update(extra)
    p.update(stage="S256-fifo-tail",diagnostic_only=True,fifo_manifest=key)
    return p,env


def report(t,data,k,i,key,part):
    owner,=r.N.glob(name(k,i)+".*")
    root=owner/"candidate"
    score=s.audit173.audit(t,data,k,owner,key)
    frames=geometry(root)
    logs=root/"fifo.jsonl"
    trace=list(map(json.loads,logs.read_bytes().splitlines()))
    need(trace and len({e["pid"] for e in trace})==1 and len(frames)==len(list(batch.groups(data))),
         "live evidence")
    matches=[]
    refs=[]
    for arm,role in (("A","native"),("B","candidate")):
        ref=q.read(part/(arm+".score.json"))
        refs.append(ref["scored"])
        home=host.OLD if i==71 else r.N
        source=geometry(home/ref["owner"]/role)
        need([(x["first"],x["request"]) for x in frames]==[(x["first"],x["request"]) for x in source],"inputs")
        pairs=list(zip(ref["scored"],score["scored"],strict=True))
        need(len(pairs)==data[5]["count"] and all(a["ordinal"]==b["ordinal"] for a,b in pairs),"order")
        matches.append(dict(arm=arm,exact=sum(a["ids"]==b["ids"] for a,b in pairs),
             different=[a["ordinal"] for a,b in pairs if a["ids"]!=b["ids"]],
             frozen_lost=[a["ordinal"] for a,b in pairs if a["correct"] and not b["correct"]],
             frozen_gain=[a["ordinal"] for a,b in pairs if not a["correct"] and b["correct"]],
             last_lost=[a["ordinal"] for a,b in pairs if a["last"] and not b["last"]],
             prefill=[[p[0] for p in x["prefill"]] for x in source]))
    a,b=refs
    original={x["ordinal"] for x,y in zip(a,b,strict=True) if x["ids"]!=y["ids"]}
    observed=set(matches[0]["different"])
    targets={x["ordinal"] for x,y in zip(a,b,strict=True) if x["correct"] and not y["correct"]}
    need(targets and targets<=original,"loss binding")
    print(json.dumps(dict(owner=owner.name,reference=prior.ORDER[k,i],profile=k,index=i,launch=key,
         manifest=t.q.digest(owner/"candidate.sha256"),proof=score["proof"],tokens=score["tokens"],
         fifo=t.q.digest(logs),decisions=trace,applied=sum(e["admitted"] is not None for e in trace),
         prefill=[[p[0] for p in x["prefill"]] for x in frames],
         recovered=len(original-observed),introduced=len(observed-original),
         unresolved=len(original&observed),targets_exact=sorted(targets-observed),
         correct=[sum(bool(e["correct"]) for e in rows) for rows in [a,b,score["scored"]]],
         versus_AB=matches,formal=False,lossless=False),sort_keys=True))


def run_stage(pin,i):
    label=name(32,i)
    q.log("waiting",tag=label)
    while True:
        ready()
        need(not list(r.N.glob(label+".*")),"duplicate")
        if (r.CONTROL/"tp4.json").exists():
            time.sleep(8)
            continue
        info=sp.check_output(["npu-smi","info"],text=True,timeout=20)
        if sorted(re.findall(r"No running processes found in NPU ([2345])\s",info))!=list("2345"):
            time.sleep(6)
            continue
        q.checked(HERE,pin)
        cmd=[q.PREFIX,"-B",str(q.ADMIT),"--config",str(r.CFG),"--wait-seconds","60",
             "tp4",label,"--","timeout","-k","95s",str(batch.TIMEOUT+170)+"s",
             *PROG,"run",pin,str(i)]
        q.log("main",tag=label)
        with (HERE/f"run-{i}.log").open("a") as sink:
            ret=sp.run(cmd,cwd=r.HOME[32],stdout=sink,stderr=sp.STDOUT)
        paths=list(r.N.glob(label+".*"))
        if ret.returncode==75 and not paths:
            time.sleep(6)
            continue
        need(ret.returncode==0 and len(paths)==1 and q.read(paths[0]/"exit_code")==0,"terminal")
        break
    q.log("released",owner=paths[0].name)
    result=json.loads(sp.check_output([*PROG,"audit",pin,str(i)],cwd=r.HOME[32],timeout=300))
    q.save(HERE/f"result{i}.json",result)
    q.log("observed",index=i,applied=result["applied"],correct=result["correct"],
          changed=result["introduced"]+result["unresolved"],lost=result["versus_AB"][0]["frozen_lost"])
    return result


def main(act,pin,i):
    need(HERE.name.startswith("tw256-fifo.") and HERE.parent==host.NEW and i in STAGES,"scope")
    q.checked(HERE,pin)
    q.checked(REF,PIN)
    for f in ("trial211.py","trial212.py"):
        need((REF/f).read_bytes()==(HERE/f).read_bytes(),"base")
    with ExitStack() as stack:
        host.bind(stack,PREV,32)
        if act!="watch":
            need(act in ("check","run","audit"),"action")
            if act!="check":
                need(q.read(CLAIM)==q.read(HERE/"identity.json") and q.read(CLAIM)["launch"]==pin,"claim")
            for obj,attr,fn in [(base,"entry",entry),(prior,"tag",name),(prior,"report",report)]:
                stack.enter_context(patch.object(obj,attr,fn))
            return prior.child(stack,act,pin,32,i)
        ready()
        need(i==STAGES[0] and not CLAIM.exists() and not list(r.N.glob("tw256-q32-*")),"unique")
        ident=dict(folder=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
                   launch=pin,stop=host.STOP,formal=False)
        q.save(CLAIM,ident)
        q.save(HERE/"identity.json",ident)
        try:
            completed=[]
            for j in STAGES:
                res=run_stage(pin,j)
                completed.append(j)
                if (res["versus_AB"][0]["frozen_lost"] or res["correct"][2]<res["correct"][0]
                        or (j==122 and (not res["applied"] or res["introduced"]>res["recovered"]))):
                    break
                if j!=STAGES[-1]:
                    time.sleep(20)
            q.save(HERE/"terminal.json",dict(formal=False,lossless=False,completed=completed))
        except BaseException as e:
            q.save(HERE/"failure.json",dict(error=str(e)[:240]))
            raise


if __name__=="__main__":
    os.umask(0o077)
    main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
