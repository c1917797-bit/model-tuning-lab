"""S311 paired co-arrival intervention on the entire original TP4 shard. Diagnostic only."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import time
from unittest.mock import patch

import trial306 as cold
from trial306 import host,q,r,need,HERE,PREV,parent,rc,prev
from clean297 import batch,ready
from pressure311 import stamp


BASE=HERE.parent/"tw306-trial.iuwe86JO"
PIN="8dd4e545e469b0f134e97ecb24b637429626508aa3e6a11e0e23a44c864a352c"
CLAIM=HERE.parent/"tw311-claim.json"
PROG=[q.PREFIX,"-B",str(HERE/"pair311.py")]
VERSIONS={"rc2":(rc.K,rc.KP,rc.builder,rc.WHEEL,rc.receipt302),
          "rc3":(cold.K,cold.KP,cold.builder,cold.WHEEL,cold.receipt306)}
ENTRY,REPORT=prev.entry,prev.report


def name(arm):
    return "tw311-"+arm+"-"+HERE.name.split(".")[-1].lower()


def fixed(pin):
    need(HERE.name.startswith("tw311-pair.") and HERE.parent==host.NEW,"scope")
    q.checked(HERE,pin)
    q.checked(BASE,PIN)
    q.pin(BASE/"result32.json","010f3d940b47ef7a863c3299381834ce638d475fe8acddba7ef8acdafc024cb8")
    q.pin(HERE.parent/"tw310-native.9htHSujx/terminal.json","3f74b3d723ed28346e63615974bd2fb7d3c17d7aed9edde62390b146b46a4a68")
    for f in BASE.glob("*.py"):
        need(f.read_bytes()==(HERE/f.name).read_bytes(),"base")
    need((HERE/"only/q311_pair.py").read_bytes()==(HERE/"pressure311.py").read_bytes(),"observer")
    for k,kp,_,_,_ in VERSIONS.values():
        q.checked(k,kp)
    q.pin(cold.RECOVERY/"result32.json","07c924ae0e9b1aec42b5b5be0f06b1010d159b88f6dfefb093eb6dd882820499")


def entry(t,data,k,root,port,key):
    spec,env=ENTRY(t,data,k,root,port,key)
    extra=dict(VLLM_PLUGINS=env["VLLM_PLUGINS"]+",q311_pair",
               PYTHONPATH=env["PYTHONPATH"]+os.pathsep+str(HERE/"only"),
               Q311_TRACE=str(root/"pressure.json"))
    env.update(extra)
    spec["plugin_env"].update(extra)
    spec.update(stage="S311-symmetric-initial-pair",diagnostic_only=True,
                family="q38_weave-"+parent.build.VERSION,observer=sha256((HERE/"pressure311.py").read_bytes()).hexdigest())
    return spec,env


def report(arm,*args):
    buf=StringIO()
    with redirect_stdout(buf):
        REPORT(*args)
    result=json.loads(buf.getvalue())
    root=r.N/result["owner"]/"candidate"
    obs=q.read(root/"pressure.json")
    data=q.read(root/"batch-01995/REQUEST.json")
    proof=result["proof"]
    v=arm=="rc3"
    need([obs["pid"]]==proof["core"] and obs["h"]==[stamp(p) for p in data["prompt"][:2]]
         and obs["first"]+obs["left"]==2 and obs["first"]==result["prefill"][0][0],"initial trace")
    if v:
        need(proof["cold_active"]==obs["activated"],"cold marker")
    orig=q.read(cold.RECOVERY/"result32.json")
    old_root=r.N/orig["owner"]/"candidate"
    p="batch-01995"
    need(q.read(root/p/"REQUEST.json")==q.read(old_root/p/"REQUEST.json"),"same input")
    compare=sum(a==b for a,b in zip(parent.stream(root/p),parent.stream(old_root/p),strict=True))
    hit=obs["first"]==2-int(v) and all(obs[z] is v for z in ("solo","cold","activated"))
    result.update(pressure=obs,arm=arm,diagnostic_only=True,free=False,same_as_original_rc2_first=compare)
    result["decision"].update(pair_observed=hit,witness=hit and result["decision"]["witness"] and v)
    print(json.dumps(result,sort_keys=True,allow_nan=False))


def child(stack,act,pin,arm):
    k,kp,builder,wheel,checker=VERSIONS[arm]
    stack.enter_context(builder.configure(k))
    target=lambda *args:name(arm)
    for obj,attr,fn in [(parent,"K",k),(parent,"KP",kp),(parent,"WHEEL",wheel),
                        (parent,"receipt297",checker),(rc,"receipt302",checker),
                        (rc,"workers",cold.workers if arm=="rc3" else rc.workers),
                        (prev,"K",k),(prev,"WHEEL",wheel),(prev,"name",target),
                        (prev,"entry",entry),(prev,"report",lambda *a:report(arm,*a))]:
        stack.enter_context(patch.object(obj,attr,fn))
    return prev.child(stack,act,pin,32)


def stage(pin,arm):
    label=name(arm)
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
             *PROG,"run",pin,arm]
        q.log("main",tag=label)
        with (HERE/f"run-{arm}.log").open("a") as sink:
            ret=sp.run(cmd,cwd=r.HOME[32],stdout=sink,stderr=sp.STDOUT)
        paths=list(r.N.glob(label+".*"))
        if ret.returncode==75 and not paths:
            time.sleep(6)
            continue
        need(ret.returncode==0 and len(paths)==1 and q.read(paths[0]/"exit_code")==0,"terminal")
        break
    q.log("released",owner=paths[0].name)
    res=json.loads(sp.check_output([*PROG,"audit",pin,arm],cwd=r.HOME[32],timeout=300))
    q.save(HERE/f"{arm}.json",res)
    q.log("observed",arm=arm,decision=res["decision"],correct=res["correct"])
    return res


def main(act,pin,arm=None):
    fixed(pin)
    with ExitStack() as stack:
        host.bind(stack,PREV,32)
        if act!="watch":
            need(arm in VERSIONS and act in ("check","run","audit"),"arguments")
            if act!="check":
                need(q.read(CLAIM)==q.read(HERE/"identity.json") and q.read(CLAIM)["launch"]==pin,"identity")
            return child(stack,act,pin,arm)
        ready()
        need(not CLAIM.exists() and not list(r.N.glob("tw311-rc*")),"unique")
        ident=dict(folder=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text(
            ).rsplit(")",1)[1].split()[19]),launch=pin,stop=host.STOP,formal=False)
        q.save(CLAIM,ident)
        q.save(HERE/"identity.json",ident)
        try:
            a=stage(pin,"rc2")
            need(a["decision"]["pair_observed"],"control did not observe pair")
            time.sleep(20)
            b=stage(pin,"rc3")
            need(a["pressure"]["h"]==b["pressure"]["h"],"pair drift")
            q.save(HERE/"terminal.json",dict(formal=False,lossless=False,free=False,accepted=False,
                 control_reproduced=a["same_as_original_rc2_first"]==32,
                 initial_restored=b["decision"]["pair_observed"] and b["decision"]["packets"][0]==32,
                 full_equal=b["decision"]["witness"]))
        except BaseException as e:
            q.save(HERE/"failure.json",dict(error=str(e)[:240]))
            raise


if __name__=="__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
