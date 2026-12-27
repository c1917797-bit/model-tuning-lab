"""Follow-up to S221. One full natural 071 pass, only after the priority work."""
from contextlib import ExitStack,redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import time
from unittest.mock import patch

import trial221 as old
from trial221 import host,batch,q,r,HERE,SERIAL,PREV,need,prior,base,ready
import hops226

REF=HERE.parent/"tw221-probe.v1BBumQt"
NUM=HERE.parent/"tw225-control.0NchBVPe"
KEY="tw226-q32-071-"+HERE.name.split(".")[-1].lower()


def tag(k,i):
    need((k,i)==(32,71),"case")
    return KEY


def entry(*args):
    spec,env=old.entry(*args)
    old_name=",q221_probe"
    names=env["VLLM_PLUGINS"]
    need(names.endswith(old_name) and names.count(old_name)==1,"probe")
    for d in (env,spec["plugin_env"]):
        d["VLLM_PLUGINS"]=names[:-len(old_name)]+",q226_probe"
        d["Q226_TRACE"]=d.pop("Q221_TRACE")
    spec.update(stage="S226-api-core-queue")
    return spec,env


def report(*args):
    capture=StringIO()
    with patch.object(old,"tag",tag),redirect_stdout(capture):
        old.report(*args)
    result=json.loads(capture.getvalue())
    need(result["owner"].startswith(KEY+".") and result["reference"]==prior.ORDER[32,71],"owner")
    path=r.N/result["owner"]/"candidate"
    extra=hops226.inspect(path,result["summary"])
    need(extra["hashes"]["arrival.jsonl"]==result["trace"],"same observation")
    print(json.dumps(dict(result,segments=extra),sort_keys=True,allow_nan=False))


def watch(pin):
    q.log("await_priority",tag=KEY)
    need(not list(r.N.glob("tw226-q*")),"duplicate")
    prog=[q.PREFIX,"-B",str(HERE/"control226.py")]
    while True:
        ready()
        need(not any((x/"failure.json").exists() for x in (NUM,SERIAL)),"priority failure")
        if not all((x/"terminal.json").is_file() for x in (NUM,SERIAL)) or (r.CONTROL/"tp4.json").exists():
            time.sleep(15)
            continue
        need(q.read(NUM/"terminal.json")==dict(formal=False,lossless=False) and
             q.read(SERIAL/"terminal.json")==dict(formal=False,reason="serial-collected-review-required"),
             "priority closure")
        need(not list(r.N.glob(KEY+".*")),"owner")
        info=sp.check_output(["npu-smi","info"],text=True,timeout=20)
        if sorted(re.findall(r"No running processes found in NPU ([2345])\s",info))!=list("2345"):
            time.sleep(6)
            continue
        q.checked(HERE,pin)
        cmd=[q.PREFIX,"-B",str(q.ADMIT),"--config",str(r.CFG),"--wait-seconds","60",
             "tp4",KEY,"--","timeout","-k","95s",str(batch.TIMEOUT+170)+"s",*prog,"run",pin]
        q.log("main",tag=KEY)
        with (HERE/"run.log").open("a") as sink:
            ret=sp.run(cmd,cwd=r.HOME[32],stdout=sink,stderr=sp.STDOUT)
        owners=list(r.N.glob(KEY+".*"))
        if ret.returncode==75 and not owners:
            time.sleep(8)
            continue
        need(ret.returncode==0 and len(owners)==1 and q.read(owners[0]/"exit_code")==0,"terminal")
        break
    q.log("released",owner=owners[0].name)
    raw=sp.check_output([*prog,"audit",pin],cwd=r.HOME[32],timeout=300)
    rec=json.loads(raw)
    q.save(HERE/"audit.json",rec)
    q.log("diagnostic_only",exact=rec["versus_AB"][0]["exact"],lost=rec["versus_AB"][0]["frozen_lost"])


def main(act,pin):
    need(HERE.name.startswith("tw226-path.") and HERE.parent==host.NEW,"scope")
    q.checked(HERE,pin)
    q.checked(REF,"574be30ee3839a1cd429bfd29853f8ab0c8de6d98d241e83b2b4e62c791bbe44")
    q.checked(SERIAL,"ef553f7137db66527c986a39e869dc516ebb7a143ebc3e8cd546e5ff3fc1e2df")
    q.checked(NUM,"bc4cdc3c3780366c405676a0dc07d5000cfc1c01312e7daad3b78c656a83df79")
    need(q.read(REF/"terminal.json")==dict(formal=False,lossless=False),"S221")
    for file in ("trial211.py","trial212.py","trial221.py","arrival221.py","site/q221_probe.py"):
        need((REF/file).read_bytes()==(HERE/file).read_bytes(),"base")
    need((HERE/"probe226.py").read_bytes()==(HERE/"site/q226_probe.py").read_bytes(),"deployed")
    with ExitStack() as stack:
        host.bind(stack,PREV,32)
        if act!="watch":
            for obj,attr,fn in [(base,"entry",entry),(prior,"tag",tag),(prior,"report",report)]:
                stack.enter_context(patch.object(obj,attr,fn))
            return prior.child(stack,act,pin,32,71)
        ident=dict(folder=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
                   launch=pin,stop=host.STOP,formal=False)
        q.save(host.NEW/"tw226-claim.json",ident)
        q.save(HERE/"identity.json",ident)
        try:
            watch(pin)
            q.save(HERE/"terminal.json",dict(formal=False,lossless=False))
        except BaseException as e:
            q.save(HERE/"failure.json",dict(error=str(e)[:240]))
            raise


if __name__=="__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
