"""Complete the original regression cohort on one fixed wheel, once per service."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import time
from unittest.mock import patch

import clean302 as rc
from clean302 import host,q,r,need,HERE,PREV,prior,builder,parent,K,KP,WHEEL
from clean297 import batch,s,u,geometry,ready

REF = HERE.parent/"tw302-clean.TfAZ8qtP"
PIN = "dfa5a54aa7e3e852e3b59bb5881ad165a7ad76d418a2f9a1e9f62c6d15a05367"
PROG = [q.PREFIX,"-B",str(HERE/"remaining307.py")]
CLAIM = HERE.parent/"tw307-claim.json"
COLD = HERE.parent/"tw306-trial.iuwe86JO"
CASES = {122:15468,14:1731,71:9134}


def name(i):
    need(i in CASES, "stage")
    return f"tw307-q32-{i:03d}-"+HERE.name.split(".")[-1].lower()


def entry(t,data,k,root,port,key):
    spec,env = rc.entry(t,data,k,root,port,key)
    need(k==32 and data[-1] in CASES, "profile")
    spec.update(stage="S307-Q32-frozen-loss-cohort",reference=prior.prior.ORDER[k,data[-1]])
    return spec,env


def stream(folder,width):
    choices = sorted(q.read(folder/"RESPONSE.json")["choices"],key=lambda y:y["index"])
    need([e["index"] for e in choices]==list(range(width)), "batch")
    return [(e["token_ids"],e["text"],e["finish_reason"],e.get("stop_reason")) for e in choices]


def report(t,data,i,key,part):
    owner,=r.N.glob(name(i)+".*")
    root=owner/"candidate"
    score=s.audit173.audit(t,data,32,owner,key)
    frames=geometry(root)
    n=data[5]["count"]
    need(n==(90 if i==122 else 384) and len(frames)==(n+31)//32 and len(score["scored"])==n,"coverage")
    refs = []
    matches = []
    for arm,role in (("A","native"),("B","candidate")):
        ref=q.read(part/(arm+".score.json"))
        refs.append(ref["scored"])
        home=host.OLD if i==71 or (i==14 and arm=="A") else r.N
        source=home/ref["owner"]/role
        prev=geometry(source)
        need([(x["first"],x["request"]) for x in frames]==[(x["first"],x["request"]) for x in prev],"inputs")
        zipped=list(zip(ref["scored"],score["scored"],strict=True))
        need(len(zipped)==n and all(a["ordinal"]==b["ordinal"] for a,b in zipped),"order")
        compared=[]
        packets=[]
        for path in sorted(root.glob("batch-*")):
            old=source/path.name
            need((old/"REQUEST.json").read_bytes()==(path/"REQUEST.json").read_bytes(),"request drift")
            width=min(32,n-len(compared))
            pairs=list(zip(stream(old,width),stream(path,width),strict=True))
            packets.append(sum(a==b for a,b in pairs))
            compared.extend(pairs)
        exact=sum(a["ids"]==b["ids"] for a,b in zipped)
        need(len(compared)==n and sum(x[0]==y[0] for x,y in compared)==exact,"HTTP binding")
        matches.append(dict(arm=arm,exact=exact,same=sum(packets),packets=packets,
             geometry=frames==prev,prefill=[[p[0] for p in x["prefill"]] for x in prev],
             different=[a["ordinal"] for a,b in zipped if a["ids"]!=b["ids"]],
             frozen_lost=[a["ordinal"] for a,b in zipped if a["correct"] and not b["correct"]],
             frozen_gain=[a["ordinal"] for a,b in zipped if not a["correct"] and b["correct"]],
             last_lost=[a["ordinal"] for a,b in zipped if a["last"] and not b["last"]]))
    a,b=refs
    original={x["ordinal"] for x,y in zip(a,b,strict=True) if x["ids"]!=y["ids"]}
    observed=set(matches[0]["different"])
    targets={x["ordinal"] for x,y in zip(a,b,strict=True) if x["correct"] and not y["correct"]}
    need(targets=={CASES[i]} and targets<=original,"loss binding")
    correct=[sum(bool(e["correct"]) for e in rows) for rows in [a,b,score["scored"]]]
    vs=matches[0]
    decision=dict(target_exact=CASES[i] not in observed, same=vs["same"],geometry=vs["geometry"],
                  witness=vs["same"]==n and vs["geometry"] and not vs["frozen_lost"] and correct[0]==correct[2],
                  accepted=False)
    print(json.dumps(dict(owner=owner.name,reference=prior.prior.ORDER[32,i],profile=32,index=i,launch=key,
         manifest=t.q.digest(owner/"candidate.sha256"),proof=score["proof"],tokens=score["tokens"],
         wheel=WHEEL,prefill=[[p[0] for p in x["prefill"]] for x in frames],count=n,
         recovered=len(original-observed),introduced=len(observed-original),
         unresolved=len(original&observed),targets_exact=sorted(targets-observed),correct=correct,
         versus_AB=matches,decision=decision,formal=False,lossless=False),sort_keys=True,allow_nan=False))


def child(stack,act,pin,i):
    k=32
    part=prior.prior.prior(k,i)
    t,data=batch.setup(stack,k,i)
    plan=batch.preview(t,data)
    release,_=prior.OLD(t,data,k,Path("/plan/candidate"),1,host.KEY)
    plan.update(plugins=release["plugin_hashes"],wheel=u.WHEEL,release=host.KEY,mode="measure")
    if i==14:
        plan.update(baseline=t.q.digest(host.OLD/"tw170-batch.8gufva77/32/part-014/results.sha256"),
                    supplement="d9228ac7b74c054b14828ada4890336bf2fc881be8951ff89000fe3dcf776b6e")
    frozen=q.read(part/"plan.json")
    if i==71:
        need(frozen["window"]==q.read(host.NEW/"window.json")["previous_window"],"prior window")
        frozen=dict(frozen,window=host.W)
    need(plan==frozen,"deployment")
    for obj,attr,fn in [(u,"SITE",K/"site"),(u,"WHEEL",WHEEL),(u,"installed",parent.installed),
                        (u,"entry",entry),(u,"tag",lambda _:name(i)),(u,"BUDGET",batch.TIMEOUT),
                        (s.audit173.ranks173,"workers",rc.workers)]:
        stack.enter_context(patch.object(obj,attr,fn))
    new,_=entry(t,data,k,Path("/plan/candidate"),1,pin)
    need(plan["argv"]==data[2].C.digest(new["argv"]) and plan["environment"]==new["base_env_sha"]
         and plan["generation"]==new["generation"] and new["common_window"]==host.W
         and new["plugin_hashes"]!=plan["plugins"] and new["wheel"]!=plan["wheel"],"comparison")
    if act=="check":
        print(name(i),data[5]["count"],int(r.active()),WHEEL)
    elif act=="run":
        u.serve(t,data,k,pin)
    else:
        need(act=="audit","action")
        report(t,data,i,pin,part)


def run_stage(pin,k):
    label=name(k)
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
             *PROG,"run",pin,str(k)]
        q.log("main",tag=label)
        with (HERE/f"run-{k}.log").open("a") as sink:
            ret=sp.run(cmd,cwd=r.HOME[32],stdout=sink,stderr=sp.STDOUT)
        paths=list(r.N.glob(label+".*"))
        if ret.returncode==75 and not paths:
            time.sleep(6)
            continue
        need(ret.returncode==0 and len(paths)==1 and q.read(paths[0]/"exit_code")==0,"terminal")
        break
    q.log("released",owner=paths[0].name)
    result=json.loads(sp.check_output([*PROG,"audit",pin,str(k)],cwd=r.HOME[32],timeout=300))
    q.save(HERE/f"result{k}.json",result)
    q.log("observed",index=k,witness=result["decision"]["witness"],correct=result["correct"],
          changed=result["introduced"]+result["unresolved"],lost=result["versus_AB"][0]["frozen_lost"])
    return result


def main(act,pin,i):
    need(HERE.name.startswith("tw307-remaining.") and HERE.parent==host.NEW and i in CASES,"scope")
    for folder,p in ((HERE,pin),(K,KP),(REF,PIN),(parent.K,parent.KP)):
        q.checked(folder,p)
    for f in REF.glob("*.py"):
        need(f.read_bytes()==(HERE/f.name).read_bytes(),"base")
    need((K/"intake297.py").read_bytes()==builder.derive((parent.K/"intake297.py").read_bytes()),"source")
    q.pin(REF/"terminal.json","018ff2eb19f6a3f89cb594007cb704c0f667b39cfe09d91e64143addaa85386d")
    q.pin(HERE.parent/"tw304-resume.KF161h3v/terminal.json","cd188cf7decbfb9d897f20b6b9c2f70e27a02d50b8eb5164ba76b12d6aae9735")
    with ExitStack() as stack:
        host.bind(stack,PREV,32)
        stack.enter_context(builder.configure(K))
        for attr,fn in [("K",K),("KP",KP),("WHEEL",WHEEL),("receipt297",rc.receipt302)]:
            stack.enter_context(patch.object(parent,attr,fn))
        if act!="watch":
            need(act in ("check","run","audit"),"mode")
            if act!="check":
                need(q.read(CLAIM)==q.read(HERE/"identity.json") and q.read(CLAIM)["launch"]==pin,"claim")
            return child(stack,act,pin,i)
        ready()
        need(i==122 and not CLAIM.exists() and not list(r.N.glob("tw307-q*")),"unique")
        ident=dict(folder=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text(
            ).rsplit(")",1)[1].split()[19]),launch=pin,stop=host.STOP,formal=False)
        q.save(CLAIM,ident)
        q.save(HERE/"identity.json",ident)
        try:
            q.log("await_S306",until=host.STOP)
            while not (COLD/"terminal.json").is_file():
                ready()
                need(not (COLD/"failure.json").exists(), "check previous owner")
                time.sleep(12)
            done=[]
            for idx in CASES:
                time.sleep(68)
                res=run_stage(pin,idx)
                done.append(dict(index=idx,decision=res["decision"]))
            q.save(HERE/"terminal.json",dict(formal=False,lossless=False,completed=done))
        except BaseException as e:
            q.save(HERE/"failure.json",dict(error=str(e)[:240]))
            raise


if __name__=="__main__":
    os.umask(0o077)
    main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
