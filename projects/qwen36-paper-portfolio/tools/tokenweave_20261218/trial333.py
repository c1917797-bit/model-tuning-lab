"""Diagnostic only. Time the ordinary rc4 API, receiver and queue on the full Q32 shard."""
from contextlib import ExitStack,redirect_stdout
from io import StringIO
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import remaining307 as base
from remaining307 import host,q,r,need,HERE,PREV,prior,parent,rc,ready,s
import trial306 as cold
import build316 as builder
import receipt316
import verdict321 as verdict


ORIG=HERE.parent/"tw307-remaining.Kkn8k53Y"
K=HERE.parent/"tw316-wheel.CSYOQRYd"
KP="c4daa16a1bc47349aa4c7b671ba7e705ec114477fc8dd01f2dd825eef028030d"
WHEEL="85bcfa975168cb8b04dc86e623ba6b623ebff666eb4abefd179d68069c244df7"
PROG=[q.PREFIX,"-B",str(HERE/"trial333.py")]
CLAIM=HERE.parent/"tw333-claim.json"
ENTRY,REPORT=base.entry,base.report


def name(i):
    need(i==122,"shard")
    return "tw333-q32-122-"+HERE.name.split(".")[-1].lower()


def entry(t,data,k,root,port,key):
    plan,env=ENTRY(t,data,k,root,port,key)
    need(k==32 and data[-1]==122 and env["VLLM_PLUGINS"]==t.h.BASE+",q38_weave"
         and env["PYTHONPATH"]==str(K/"site")
         and not {"Q311_TRACE","Q315_ROUTE"}.intersection(env),"unassisted")
    extra=dict(PYTHONPATH=env["PYTHONPATH"]+os.pathsep+str(HERE/"only"),
               VLLM_PLUGINS=env["VLLM_PLUGINS"]+",q333_probe",Q333_TRACE=str(root))
    env.update(extra)
    plan["plugin_env"].update(extra)
    plan.update(stage="S333-transport-observation",family="q38_weave-"+builder.VERSION,
                diagnostic_only=True,observer=sha256((HERE/"only/q333_probe.py").read_bytes()).hexdigest())
    return plan,env


def report(t,data,i,key,part):
    capture=StringIO()
    with redirect_stdout(capture):
        REPORT(t,data,i,key,part)
    row=json.loads(capture.getvalue())
    root=r.N/row["owner"]/"candidate"
    need(row["count"]==90 and row["wheel"]==WHEEL and len(set(row["proof"]["pids"]))==4
         and not (root/"pressure.json").exists(), "service scope")
    traces={p.name:sha256(p.read_bytes()).hexdigest() for p in root.glob("q333_*.bin")}
    old=set(q.read(ORIG/"result122.json")["versus_AB"][0]["different"])
    new=set(row["versus_AB"][0]["different"])
    row.update(free=False,diagnostic_only=True,trace=traces,compared_to_rc2=dict(restored=sorted(old-new),
               introduced=sorted(new-old),remaining=sorted(old&new)))
    print(json.dumps(row,sort_keys=True,allow_nan=False))


def fixed(pin):
    need(HERE.name.startswith("tw333-trace.") and HERE.parent==host.NEW,"scope")
    for folder,p in ((HERE,pin),(K,KP),(ORIG,verdict.LAUNCH)):
        q.checked(folder,p)
    for f in ORIG.glob("*.py"):
        need(f.read_bytes()==(HERE/f.name).read_bytes(),"base")
    for n in ("build316.py","idle315.py","build297.py"):
        need((HERE/n).read_bytes()==(K/n).read_bytes(),"implementation")
    need((HERE/"probe333.py").read_bytes()==(HERE/"only/q333_probe.py").read_bytes(),"observer")
    need((K/"intake297.py").read_bytes()==(K/"site/q38_weave/intake.py").read_bytes(),"intake")
    q.pin(HERE.parent/"tw325-free.VjsycXkj/result122.json","49edb8db9f4a0fddc9e458ebf6218d12924fe81afe9a97cb7cda9534c9d87996")
    q.pin(HERE.parent/"tw323-free.B9xN55cl/result122.json","3d79c2ecd4add555c8b3afe72715e06688d2170a8d6348b44d64ae0ce4d254ed")
    q.pin(ORIG/"result122.json",verdict.RECEIPT)
    q.pin(HERE.parent/"tw320-recheck.PpSqAyzB/free.json","33cde80952f7b1db4baf842e31ac1656d4822c6c7a19e6ad622c3076cc64c063")
    q.pin(HERE.parent/"tw317-review.HasuEmcb/free.json","48b97e7e1fa78ae81848b9d9a38275c9849b48fb4339bbe29c6af1d5193e2aa3")
    q.pin(HERE.parent/"tw321-verdict.spClJgIA/loss.json","36c6193f0f90bae9120639f44f74110ecd3c11c16a934440001d3e840740449e")


def main(act,pin,i):
    fixed(pin)
    need(act in ("check","watch","run","audit","review") and i==122,"args")
    if act=="review":
        result=HERE/"result122.json"
        q.pin(result,q.read(HERE/"terminal.json")["audit"])
        check=verdict.replay(base,lambda:main("audit",pin,i),result,sha256(result.read_bytes()).hexdigest(),
             HERE.parent/"tw195-resume.4gXHL2fW/32/part-122",HERE.parent,verdict.TARGETS)
        print(json.dumps(check,sort_keys=True))
        return
    with ExitStack() as stack:
        host.bind(stack,PREV,32)
        stack.enter_context(builder.configure(K))
        for obj,attr,fn in [(parent,"K",K),(parent,"KP",KP),(parent,"WHEEL",WHEEL),
                  (parent,"receipt297",receipt316),(rc,"receipt302",receipt316),(rc,"workers",cold.workers),
                  (base,"K",K),(base,"WHEEL",WHEEL),(base,"name",name),(base,"entry",entry),
                  (base,"PROG",PROG),(base,"report",report)]:
            stack.enter_context(patch.object(obj,attr,fn))
        if act!="watch":
            if act!="check":
                need(q.read(CLAIM)==q.read(HERE/"identity.json") and q.read(CLAIM)["launch"]==pin,"bound")
            return base.child(stack,act,pin,i)
        ready()
        need(not CLAIM.exists() and not list(r.N.glob("tw333-q*")),"unique")
        ident=dict(folder=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text(
            ).rsplit(")",1)[1].split()[19]),launch=pin,stop=host.STOP,formal=False)
        q.save(CLAIM,ident)
        q.save(HERE/"identity.json",ident)
        try:
            result=base.run_stage(pin,i)
            q.save(HERE/"terminal.json",dict(formal=False,lossless=False,decision=result["decision"],
                   audit=sha256((HERE/"result122.json").read_bytes()).hexdigest()))
        except BaseException as e:
            q.save(HERE/"failure.json",dict(error=str(e)[:240]))
            raise


if __name__=="__main__":
    os.umask(0o077)
    main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
