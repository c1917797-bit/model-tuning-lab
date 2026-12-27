"""Isolated free queue timing, no changes to the measured wheel or installed A."""
from contextlib import ExitStack
from pathlib import Path
import json
import os
import re
import subprocess as sp
import sys
import time
from unittest.mock import patch

import trial212 as prior
from trial212 import base, q, r, s, u, host, batch, need, HERE, SERIAL, PREV, handoff, ready, geometry
from arrival221 import summarize

ORDER = ((32,122),(32,71))
PIN212 = "aef732cf3bd713b026f9881df9c96e935e6a23260b99292e74474e84209bd25e"


def tag(k,i):
    return f"tw221-q{k}-{i:03d}-"+HERE.name.split(".")[-1].lower()


def entry(t,data,k,root,port,key):
    p,env=s.entry(t,data,k,root,port,key)
    extra=dict(PYTHONPATH=str(HERE/"site")+os.pathsep+str(u.SITE),
               VLLM_PLUGINS=env["VLLM_PLUGINS"]+",q221_probe",Q221_TRACE=str(root/"arrival.jsonl"))
    env.update(extra)
    p["plugin_env"].update(extra)
    p.update(stage="S221-free-observe",diagnostic_only=True,arrival_manifest=key)
    return p,env


def report(t,data,k,i,key,part):
    owner,=r.N.glob(tag(k,i)+".*")
    root=owner/"candidate"
    score=s.audit173.audit(t,data,k,owner,key)
    frames=geometry(root)
    logs=root/"arrival.jsonl"
    before=t.q.digest(logs)
    trace=[json.loads(line) for line in logs.read_text().splitlines()]
    sizes=[len(q.read(p/"REQUEST.json")["prompt"]) for p in sorted(root.glob("batch-*"))]
    need(len(sizes)==len(list(batch.groups(data))) and sum(sizes)==data[5]["count"],"packets")
    summary=summarize(trace,sizes,frames)
    need(t.q.digest(logs)==before,"trace changed")
    matches=[]
    for arm,role in (("A","native"),("B","candidate")):
        ref=q.read(part/(arm+".score.json"))
        home=host.OLD if i==71 else r.N
        source=geometry(home/ref["owner"]/role)
        need([(x["first"],x["request"]) for x in frames]==[(x["first"],x["request"]) for x in source],"inputs")
        pairs=list(zip(ref["scored"],score["scored"],strict=True))
        need(len(pairs)==sum(sizes) and all(x["ordinal"]==y["ordinal"] for x,y in pairs),"order")
        for wave,old,current in zip(summary["packets"],source,frames,strict=True):
            wave[arm]=dict(first_two=[p[0] for p in old["prefill"][:2]],
                           all_steps_equal=old["steps"]==current["steps"])
        matches.append(dict(arm=arm,exact=sum(x["ids"]==y["ids"] for x,y in pairs),
             different=[x["ordinal"] for x,y in pairs if x["ids"]!=y["ids"]],
             frozen_lost=[x["ordinal"] for x,y in pairs if x["correct"] and not y["correct"]],
             last_lost=[x["ordinal"] for x,y in pairs if x["last"] and not y["last"]]))
    print(json.dumps(dict(owner=owner.name,reference=prior.ORDER[k,i],profile=k,index=i,launch=key,
        manifest=t.q.digest(owner/"candidate.sha256"),proof=score["proof"],tokens=score["tokens"],
        trace=before,summary=summary,versus_AB=matches,formal=False,lossless=False),sort_keys=True))


def watch(pin):
    ready()
    need(not list(r.N.glob("tw221-q*")),"duplicate")
    prev=handoff()
    need(prev and prev.startswith("tw209-"),"serial handoff")
    for k,i in ORDER:
        name=tag(k,i)
        prog=[q.PREFIX,"-B",str(HERE/"trial221.py")]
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
    need(HERE.name.startswith("tw221-probe.") and HERE.parent==host.NEW and (k,i) in ORDER,"scope")
    q.checked(HERE,pin)
    legacy=HERE.parent/"tw212-burst.DpDhqtQl"
    q.checked(legacy,PIN212)
    for name in ("trial211.py","trial212.py"):
        need((HERE/name).read_bytes()==(legacy/name).read_bytes(),"base")
    need(q.read(legacy/"terminal.json")==dict(formal=False,lossless=False),"S212")
    q.checked(SERIAL,"ef553f7137db66527c986a39e869dc516ebb7a143ebc3e8cd546e5ff3fc1e2df")
    with ExitStack() as stack:
        host.bind(stack,PREV,k)
        if act!="watch":
            for obj,attr,fn in [(base,"entry",entry),(prior,"tag",tag),(prior,"report",report)]:
                stack.enter_context(patch.object(obj,attr,fn))
            return prior.child(stack,act,pin,k,i)
        ident=dict(folder=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
                   launch=pin,stop=host.STOP,formal=False)
        q.save(host.NEW/"tw221-claim.json",ident)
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
