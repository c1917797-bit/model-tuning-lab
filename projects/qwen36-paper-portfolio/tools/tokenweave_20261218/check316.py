"""S316. One rc4 test against the sealed S311 controls, diagnostic only."""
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
import build316, receipt316
from trial306 import host,q,r,need,HERE,PREV,parent,rc,prev
from clean297 import batch,ready
from pressure311 import stamp


BASE=HERE.parent/"tw306-trial.iuwe86JO"
PIN="8dd4e545e469b0f134e97ecb24b637429626508aa3e6a11e0e23a44c864a352c"
CLAIM=HERE.parent/"tw316-claim.json"
PROG=[q.PREFIX,"-B",str(HERE/"check316.py")]
VERSIONS={"rc4":(HERE.parent/"tw316-wheel.CSYOQRYd",
          "c4daa16a1bc47349aa4c7b671ba7e705ec114477fc8dd01f2dd825eef028030d",build316,
          "85bcfa975168cb8b04dc86e623ba6b623ebff666eb4abefd179d68069c244df7",receipt316)}
CONTROL=HERE.parent/"tw311-pair.wv8Qvgqr"
ENTRY,REPORT=prev.entry,prev.report


def name(arm):
    return "tw316-"+arm+"-"+HERE.name.split(".")[-1].lower()


def fixed(pin):
    need(HERE.name.startswith("tw316-cold.") and HERE.parent==host.NEW,"scope")
    q.checked(HERE,pin)
    q.checked(BASE,PIN)
    q.pin(BASE/"result32.json","010f3d940b47ef7a863c3299381834ce638d475fe8acddba7ef8acdafc024cb8")
    q.pin(HERE.parent/"tw310-native.9htHSujx/terminal.json","3f74b3d723ed28346e63615974bd2fb7d3c17d7aed9edde62390b146b46a4a68")
    for f in BASE.glob("*.py"):
        need(f.read_bytes()==(HERE/f.name).read_bytes(),"base")
    need((HERE/"only/q311_pair.py").read_bytes()==(HERE/"pressure311.py").read_bytes(),"observer")
    q.pin(CONTROL/"rc2.json","62b9619c42cb7f23cb700547f9663ba7ab1d3d3cdc09604978703b22a19bc18b")
    q.pin(CONTROL/"rc3.json","e70e0828a66f7372173bde1b204817ef8c2ac980827b003c658840580d9ea884")
    q.pin(CONTROL/"terminal.json","bfe0d4b9c430f60b6cb4985aa1aae0b00b717935b259d9bf22813816a2648e51")
    need((CONTROL/"pressure311.py").read_bytes()==(HERE/"pressure311.py").read_bytes(),"test control")
    need(q.read(CONTROL/"terminal.json")["control_reproduced"] and not
         q.read(CONTROL/"rc3.json")["pressure"]["activated"],"controls")
    need((HERE/"receipt316.py").read_bytes()==(HERE/"receipt306.py").read_bytes().replace(
         b"0.2.2rc3",b"0.2.2rc4"),"version")
    for k,kp,_,_,_ in VERSIONS.values():
        q.checked(k,kp)
        for f in ("idle315.py","build316.py","build297.py"):
            need((k/f).read_bytes()==(HERE/f).read_bytes(),"candidate files")
        need((k/"intake297.py").read_bytes()==build316.idle315.derive(
             (cold.K/"intake297.py").read_bytes()),"candidate source")
    q.pin(cold.RECOVERY/"result32.json","07c924ae0e9b1aec42b5b5be0f06b1010d159b88f6dfefb093eb6dd882820499")


def entry(t,data,k,root,port,key):
    spec,env=ENTRY(t,data,k,root,port,key)
    extra=dict(VLLM_PLUGINS=env["VLLM_PLUGINS"]+",q311_pair",
               PYTHONPATH=env["PYTHONPATH"]+os.pathsep+str(HERE/"only"),
               Q311_TRACE=str(root/"pressure.json"))
    env.update(extra)
    spec["plugin_env"].update(extra)
    spec.update(stage="S316-idle-loop-pair",diagnostic_only=True,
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
    v=arm=="rc4"
    need([obs["pid"]]==proof["core"] and obs["h"]==[stamp(p) for p in data["prompt"][:2]]
         and obs["first"]+obs["left"]==2 and obs["first"]==result["prefill"][0][0],"initial trace")
    need(obs["h"]==q.read(CONTROL/"rc3.json")["pressure"]["h"],"initial pair drift")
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
                        (rc,"workers",cold.workers if arm=="rc4" else rc.workers),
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
        need(not CLAIM.exists() and not list(r.N.glob("tw316-rc*")),"unique")
        ident=dict(folder=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text(
            ).rsplit(")",1)[1].split()[19]),launch=pin,stop=host.STOP,formal=False)
        q.save(CLAIM,ident)
        q.save(HERE/"identity.json",ident)
        try:
            result=stage(pin,"rc4")
            q.save(HERE/"terminal.json",dict(formal=False,lossless=False,free=False,decision=result["decision"]))
        except BaseException as e:
            q.save(HERE/"failure.json",dict(error=str(e)[:240]))
            raise


if __name__=="__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
