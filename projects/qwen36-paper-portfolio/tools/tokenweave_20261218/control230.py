"""BS32 single sender diagnostic. No hooks in vLLM and no imported output order."""
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

import queue202 as q
from queue202 import lease,runner,score,read,save,check,digest
from plan160 import tag
import order174
import long174
from burst230 import dispatch,verify

HERE=Path(__file__).resolve().parent
REF=q.E/"tw202-pairs.byqoKWRE"
PARENT="8f10598920f0bf346cca573f34c2b9045620d8bc29028e54df3954c8d74b9a24"
PRIOR=q.L/"tw229-place.SKKQs4KD"
KEY="614fb1d2ab1515c48c6212837cbf61ca2bc70f47ce5aa81c8dc63c830bf56943"
PROG=[sys.executable,"-B",str(HERE/"control230.py")]


def name(k,arm):
    check(k in (32,64) and arm in ("a1","a2","b1"),"arm")
    return f"ingress230-{k}-{arm}-"+HERE.name.split(".")[-1].lower()


@lru_cache(maxsize=1)
def context(k):
    t=score.context(q.D,k)
    t.unified=True
    plan=runner.client.qualification(t,q.PLAN,q.Q/f"proof{k}.json",q.PROOFS[k])
    return t,plan


def setup(k,arm):
    t,plan=context(k)
    slot,=[s for s in plan["slots"] if s["arm"]==arm[0].upper() and s["round"]==int(arm[1])]
    check(tuple(t.h.KEYS)==tuple(order174.fc.KEYS) and len(t.prompts)==34 and
          t.wire.request_case.__globals__.get("opener")==t.wire.opener,"base")
    return t,plan,slot


def entry(t,plan,slot,owner,port,pin,stamp):
    x,env=runner.entry(t,plan,slot,owner,port,q.PROOFS[t.k])
    return dict(x,main=stamp,launch=pin,diagnostic_only=True,formal=False,
                transport="S230-single-sender"),env


def run(k,arm,pin):
    t,plan,slot=setup(k,arm)
    owner=t.h.owner_dir()
    stamp,now,left=lease.live(t,owner)
    check(owner.parent==q.E and owner.name.startswith("tw-"+name(k,arm)+".") and left>2100,"MAIN")
    port=t.h.open_port()
    home,argv,env,_=runner.deployment(t).materialize(t,plan,slot,owner,port)
    record,expected=entry(t,plan,slot,owner,port,pin,stamp)
    check(env==expected and argv==record["argv"],"deployment")
    save(home/"ENTRY_PLAN.json",record)
    def exercise():
        os.environ["NO_PROXY"]=os.environ["no_proxy"]="127.0.0.1,localhost"
        check(lease.live(t,owner)[0]==stamp,"lease")
        with dispatch(t,port) as task:
            long174.collect(t,home,port,now+1530,tag(record))
        save(home/"dispatch.json",task.report())
    runner.serve(t,home,argv,env,port,exercise)
    print("DIAGNOSTIC_TREE",runner.tree(home),flush=True)


def inspect(k,arm,pin):
    t,plan,slot=setup(k,arm)
    owner=q.owner(name(k,arm))
    stamp=lease.closed(t,owner)
    score.qa.closed(owner)
    role="native" if arm[0]=="a" else "candidate"
    home=owner/role
    tree=runner.tree(home)
    markers=[s for s in (owner/"stdout.log").read_text().splitlines() if s.startswith("DIAGNOSTIC_TREE")]
    check(markers==["DIAGNOSTIC_TREE "+tree] and
          digest(owner/"stdout.log")+"  stdout.log" in (owner/"SHA256SUMS").read_text().splitlines(),"closure")
    x=read(home/"ENTRY_PLAN.json")
    expected,env=entry(t,plan,slot,owner,x["port"],pin,stamp)
    check(x==expected and read(home/"cleanup.json")==dict(pid=read(home/"pid.json")["pid"],server_exit=0),"service")
    runner.deployment(t).verify_stage(t,home,slot["arm"],env)
    client=read(home/"client/CLIENT_RESULT.json")
    check(client["binding"]==tag(x) and client["diagnostic_only"] and not x["profiling"],"client")
    stats,raw=score.readback(t,home,slot["arm"],unified=True)
    records=read(home/"dispatch.json")
    span=verify(records,t.h.KEYS[2:],raw[2:],client["release_ns"])
    stream=order174.packets(home,k,stats["client_sha256"])
    check(runner.tree(home)==tree and stats["peak_http"]==32,"integrity")
    rec=dict(profile=k,arm=arm,owner=owner.name,launch=pin,tree=tree,
             client=stats["client_sha256"],release_to_last_write_ns=span,
             order=[int(r.split("-")[-1]) for r in stream["order"]],
             steps=len(stream["frames"]),direct=stats["direct_calls"],
             apc=stats["apc_hit_tokens"],metrics=stats["metrics"],formal=False,lossless=False)
    return rec,stream


def audit(k,arm,pin):
    rec,x=inspect(k,arm,pin)
    if arm!="a1":
        first,base=inspect(k,"a1",pin)
        check(first==read(HERE/(name(k,"a1")+".json")) and first["owner"]!=rec["owner"],"reference")
        rec["comparison"]=order174.compare(base,x)
        rec["all_packets"]=all(base["rows"][key]["widths"]==x["rows"][key]["widths"] for key in x["order"])
    print(json.dumps(rec,sort_keys=True,allow_nan=False))


def collect(pin,w):
    check(not list(q.E.glob("tw-ingress230-*")) and digest(PRIOR/"launch.sha256")==KEY,"prior")
    ident=dict(job=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
               launch=pin,until=w["utc_stop"],formal=False)
    save(q.E/"tw230-claim.json",ident)
    save(HERE/"identity.json",ident)
    try:
        q.log("await_qa",until=w["utc_stop"])
        while not (PRIOR/"terminal.json").is_file():
            q.live(w)
            check(not (PRIOR/"failure.json").exists(),"prior failure")
            time.sleep(10)
        q.PROGRAM=PROG
        outcome={}
        for k in (32,64):
            for arm in ("a1","a2","b1"):
                key=name(k,arm)
                q.take(pin,w,k,key,None)
                out=sp.check_output([*PROG,"audit",pin,str(k),key],cwd=HERE,timeout=420)
                rec=json.loads(out)
                save(HERE/(key+".json"),rec)
                same=rec.get("comparison",{}).get("matched")
                ranks=sum(i==j for i,j in enumerate(rec["order"]))
                q.log("diagnostic",profile=k,arm=arm,matched=same,in_order=ranks)
                outcome[str(k)]=dict(last=arm,matched=same)
                if arm=="a2" and (same!=32 or not rec["all_packets"] or rec["comparison"]["same_http_rank"]!=32):
                    break
                time.sleep(20)
            if outcome[str(k)]!=dict(last="b1",matched=32):
                break
        save(HERE/"terminal.json",dict(outcome=outcome,formal=False,lossless=False))
    except BaseException as e:
        save(HERE/"failure.json",dict(error=str(e)[:250]))
        raise


def main(act,pin,*args):
    check(HERE==q.HERE and HERE.name.startswith("tw202-pairs.ingress230.")
          and digest(REF/"launch.sha256")==PARENT,"scope")
    w=q.guard(pin)
    if act=="collect":
        return collect(pin,w)
    if act=="check":
        for k in (32,64):
            for arm in ("a1","a2","b1"):
                t,plan,slot=setup(k,arm)
                print(name(k,arm),slot["key"],q.live(w))
        return
    k=int(args[0])
    arm,=[a for a in ("a1","a2","b1") if name(k,a)==args[1]]
    check(act in ("run","audit"),"action")
    (run if act=="run" else audit)(k,arm,pin)


if __name__=="__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
