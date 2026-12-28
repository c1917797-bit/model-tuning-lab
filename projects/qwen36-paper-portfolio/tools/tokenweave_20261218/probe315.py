"""One original HTTP batch to locate the real cold branch bypass. No scheduled answer or shape."""
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch
import pair311 as pair
from pair311 import host,q,r,need,HERE,PREV,parent,rc,prev,cold,batch,ready,stamp
from clean297 import u,s,geometry


BASE=HERE.parent/"tw311-pair.wv8Qvgqr"
PIN="32d29f5fe6c7bd124c3ebcf823426193ce5690f5db45bae175ab7a4121629208"
CLAIM=HERE.parent/"tw315-claim.json"
PROG=[q.PREFIX,"-B",str(HERE/"probe315.py")]
SERVE=u.serve
ENTRY=pair.entry


def name(_):
    return "tw315-idle-"+HERE.name.split(".")[-1].lower()


def entry(t,data,k,root,port,key):
    spec,env=ENTRY(t,data,k,root,port,key)
    extra=dict(VLLM_PLUGINS=env["VLLM_PLUGINS"]+",q315_route",Q315_ROUTE=str(root/"route.jsonl"))
    env.update(extra)
    spec["plugin_env"].update(extra)
    spec.update(stage="S315-initial-route-only",rows_observed=32,
                route=sha256((HERE/"only/q315_route.py").read_bytes()).hexdigest())
    return spec,env


def subset(data):
    need(data[5]["count"]==len(data[6])==384,"parent")
    v=list(data)
    v[5]=dict(v[5],count=32)
    v[6]=v[6][:32]
    return tuple(v)


def serve(t,data,k,pin):
    return SERVE(t,subset(data),k,pin)


def report(arm,t,data,k,pin,part):
    owner,=r.N.glob(name(arm)+".*")
    root=owner/"candidate"
    score=s.audit173.audit(t,subset(data),32,owner,pin)
    obs=q.read(root/"pressure.json")
    route=[json.loads(line) for line in (root/"route.jsonl").read_bytes().splitlines()]
    need({z["pid"] for z in route}==set(score["proof"]["core"])=={obs["pid"]} and
         [z["kind"] for z in route].count("ADD")==1 and route[-1]["kind"]=="ADD","trace identity")
    f="batch-01995"
    ref=host.OLD/q.read(part/"A.score.json")["owner"]/"native"
    old=host.NEW/q.read(BASE/(arm+".json"))["owner"]/"candidate"
    other=host.NEW/q.read(BASE/"rc2.json")["owner"]/"candidate"
    frames=geometry(root)
    need(len(frames)==1 and obs["first"]==frames[0]["prefill"][0][0] and obs["left"]+obs["first"]==2,
         "packet geometry")
    row=q.read(root/f/"REQUEST.json")
    need([stamp(a) for a in row["prompt"][:2]]==obs["h"] and len(row["prompt"])==32,"inputs")
    comparisons=[]
    for base in (ref,old,other):
        need(q.read(base/f/"REQUEST.json")==row,"same request")
        comparisons.append(sum(x==y for x,y in zip(parent.stream(root/f),parent.stream(base/f),strict=True)))
    print(json.dumps(dict(owner=owner.name,launch=pin,manifest=t.q.digest(owner/"candidate.sha256"),
        observations=route,pressure=obs,geometry=frames[0]["prefill"],decision=dict(same=comparisons),
        wheel=cold.WHEEL,proof=score["proof"],correct=score["correct"],tokens=score["tokens"],
        formal=False,lossless=False,free=False,accepted=False),sort_keys=True))


def main(act,pin,arm="rc3"):
    need(HERE.name.startswith("tw315-probe.") and HERE.parent==host.NEW and arm=="rc3","scope")
    q.checked(BASE,PIN)
    q.checked(HERE,pin)
    for f in BASE.glob("*.py"):
        need((HERE/f.name).read_bytes()==f.read_bytes(),"sealed scripts")
    need((HERE/"only/q311_pair.py").read_bytes()==(BASE/"pressure311.py").read_bytes(),"pair fixture")
    with ExitStack() as stack:
        host.bind(stack,PREV,32)
        for obj,key,val in [(pair,"entry",entry),(pair,"PROG",PROG),(pair,"name",name),
                            (pair,"report",report),(u,"serve",serve)]:
            stack.enter_context(patch.object(obj,key,val))
        if act!="watch":
            need(act in ("run","audit","check"),"mode")
            if act!="check":
                need(q.read(CLAIM)==q.read(HERE/"identity.json") and q.read(CLAIM)["launch"]==pin,"bound")
            return pair.child(stack,act,pin,arm)
        ready()
        need(not CLAIM.exists() and not list(r.N.glob("tw315-idle*")),"unique")
        ident=dict(folder=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text(
            ).rsplit(")",1)[1].split()[19]),launch=pin,stop=host.STOP,formal=False)
        q.save(CLAIM,ident)
        q.save(HERE/"identity.json",ident)
        try:
            q.log("await_S311")
            while not (BASE/"terminal.json").is_file():
                ready()
                need(not (BASE/"failure.json").exists(),"no closure")
                time.sleep(8)
            control=q.read(BASE/"rc3.json")
            need(control["pressure"]["first"]==2 and not control["pressure"]["activated"]
                 and control["wheel"]==cold.WHEEL,"no cold bypass")
            time.sleep(12)
            result=pair.stage(pin,arm)
            q.save(HERE/"terminal.json",dict(formal=False,lossless=False,decision=result["decision"]))
        except BaseException as e:
            q.save(HERE/"failure.json",dict(error=str(e)[:240]))
            raise


if __name__=="__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
