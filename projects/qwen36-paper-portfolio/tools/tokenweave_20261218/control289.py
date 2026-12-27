"""Single input socket, only consume ready messages during the initial engine step."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
import json
import os
import re
import subprocess as sp
import sys
import time
from unittest.mock import patch

import control226 as parent
from control226 import q, r, HERE, host, PREV, SERIAL, NUM, batch, need, ready, base, prior
import hops287
import tail289

KEY="tw289-q32-071-"+HERE.name.split(".")[-1].lower()
REF=HERE.parent/"tw226-path.J16BLT0O"
PIN="0ecccd32ea5d78104f5db575f93fe5b04962a44443af050961fc75b380b48052"


def entry(*args):
    spec,env=parent.entry(*args)
    names=env["VLLM_PLUGINS"]
    need(names.endswith(",q226_probe") and "q287_probe" not in names,"probe")
    for d in (env,spec["plugin_env"]):
        d["VLLM_PLUGINS"]=names+",q289_tail"
    spec.update(stage="S289-in-step")
    return spec,env


def report(*args):
    capture=StringIO()
    with redirect_stdout(capture):
        parent.report(*args)
    result=json.loads(capture.getvalue())
    path=r.N/result["owner"]/"candidate"
    out=hops287.inspect(path,result)
    who=q.read(path/"direct.json")
    first=hops287.decode((path/"socket.bin").read_bytes())[0]
    need(who==dict(pid=first[1],tid=first[2],blocking=True,sockets=1),"receiver")
    hits,empty,native=tail289.ROW.unpack((path/"tail.bin").read_bytes())
    need(hits+native>=out["tags"] and native>=empty,"phase coverage")
    print(json.dumps(dict(result,receiver=out,direct=who,tail=dict(hits=hits,empty=empty,native=native)),
                     sort_keys=True,allow_nan=False))


def watch(pin):
    q.log("await_priority",tag=KEY)
    need(not list(r.N.glob("tw289-q*")),"duplicate")
    prog=[q.PREFIX,"-B",str(HERE/"control289.py")]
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
    need(HERE.name.startswith("tw289-path.") and HERE.parent==host.NEW,"scope")
    q.checked(HERE,pin)
    previous=HERE.parent/"tw287-path.UEgHPX8I"
    q.checked(previous,"c908efa6d1833a7a519ee451dc47d3029e3085a9709e6faadc036c91b93c4c0b")
    q.pin(previous/"audit.json","3af0e51eeff7a109c94c6ca9d61c729157bf312fa5a4eeeccaaf9cc66afb79b2")
    need(q.read(previous/"terminal.json")==dict(formal=False,lossless=False),"S287")
    for f in ("hops287.py","probe287.py","site/q287_probe.py"):
        need((previous/f).read_bytes()==(HERE/f).read_bytes(),"base probe")
    need((HERE/"direct288.py").read_bytes()==(HERE/"site/q288_direct.py").read_bytes(),"receiver")
    blocking=HERE.parent/"tw288-path.bxcIBbW2"
    q.checked(blocking,"862524fce21658407ae3caee7f1503d5a7f28f0c75dc19978a3bf10f0a12c639")
    q.pin(blocking/"audit.json","0ac2673feec8f181a0845511dc06809addf87fc4ed80bda3fba33ddf6eda6d0c")
    need(q.read(blocking/"terminal.json")==dict(formal=False,lossless=False),"S288")
    need((HERE/"direct288.py").read_bytes()==(blocking/"direct288.py").read_bytes(),"base")
    need((HERE/"tail289.py").read_bytes()==(HERE/"site/q289_tail.py").read_bytes(),"receiver")
    q.checked(REF,PIN)
    q.checked(SERIAL,"ef553f7137db66527c986a39e869dc516ebb7a143ebc3e8cd546e5ff3fc1e2df")
    q.checked(NUM,"bc4cdc3c3780366c405676a0dc07d5000cfc1c01312e7daad3b78c656a83df79")
    need(q.read(REF/"terminal.json")==dict(formal=False,lossless=False),"S226")
    for line in (REF/"launch.sha256").read_text().splitlines():
        file=line.split("  ",1)[1]
        need((REF/file).read_bytes()==(HERE/file).read_bytes(),"base")
    need((HERE/"probe287.py").read_bytes()==(HERE/"site/q287_probe.py").read_bytes(),"deployed")
    with ExitStack() as stack:
        host.bind(stack,PREV,32)
        stack.enter_context(patch.object(parent,"KEY",KEY))
        if act!="watch":
            for obj,attr,fn in [(base,"entry",entry),(prior,"tag",parent.tag),(prior,"report",report)]:
                stack.enter_context(patch.object(obj,attr,fn))
            return prior.child(stack,act,pin,32,71)
        ident=dict(folder=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
                   launch=pin,stop=host.STOP,formal=False)
        q.save(host.NEW/"tw289-claim.json",ident)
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
