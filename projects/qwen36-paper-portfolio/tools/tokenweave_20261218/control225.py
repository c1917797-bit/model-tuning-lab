"""Only fill the two outstanding same-intake numerical checks for part 017."""
from contextlib import ExitStack
from pathlib import Path
import json
import os
import re
import subprocess as sp
import sys
import time
from unittest.mock import patch

import control210 as c
from control210 import HERE, PREV, FILL, TOOLS, host, need, q, r, s, u, batch

SERIAL=HERE.parent/"tw209-serial.TRU5Lrmx"
POOL=HERE.parent.parent/"e2e-48h-20261226T102424Z.2xVT5rEr/tw202-pairs.pool224.acwT9HP5"
PINS={(32,17):"a368d1558d5cbe679c69204df9dd1046b141eee6bc2f944fd8b9141f7f8f164d",
      (64,17):"9e734a78e12e04f8e31d680136d63d09832fc0fe16c654bf94dc97596cd9e74e"}


def tag(k,i):
    return f"tw225-q{k}-{i}-"+HERE.name.split(".")[-1].lower()


def entry(*args):
    spec,env=c.entry(*args)
    need(env["Q38_WEAVE_MODE"]=="verify" and env["VLLM_PLUGINS"].endswith(",q191_gate"),"mode")
    spec.update(stage="S225-input-control")
    return spec,env


def child(stack,act,pin,k):
    part=FILL/str(k)/"part-017"
    q.pin(part/"results.sha256",PINS[k,17])
    code=("from review200 import *; job=Path(sys.argv[1]); "
          "m=read(job.parent/'tw195-resume.4gXHL2fW/map.json'); "
          "check(catalog187.packet_digest(m)==catalog187.EXPECTED,'map'); "
          "rec=supplement(job,job.parent.parent/OLD/catalog187.JOB,m,int(sys.argv[2]),17); "
          "check(rec['frozen_lost']==[2122],'unverified loss')")
    sp.run([q.PREFIX,"-B","-c",code,str(FILL),str(k)],cwd=TOOLS,timeout=100,check=True)
    t,data=batch.setup(stack,k,17)
    plan=batch.preview(t,data)
    release,_=s.entry(t,data,k,Path("/plan/candidate"),1,host.KEY)
    plan.update(plugins=release["plugin_hashes"],wheel=u.WHEEL,release=host.KEY,mode="measure",
                baseline=t.q.digest(host.OLD/f"tw170-batch.8gufva77/{k}/part-017/results.sha256"),
                supplement="d9228ac7b74c054b14828ada4890336bf2fc881be8951ff89000fe3dcf776b6e")
    need(plan==q.read(part/"plan.json"),"deployment")
    layout=c.instructions(data,part)
    path=c.admission(k,17)
    need(len(layout)==13 and all(sum(map(len,p))==32 for p in layout[:-1]),"coverage")
    if act=="prepare":
        q.save(path,layout)
        print(k,[list(map(len,x)) for x in layout])
        return
    need(q.read(path)==layout,"plan")
    p,_=entry(t,data,k,Path("/plan/candidate"),1,pin)
    need(plan["argv"]==data[2].C.digest(p["argv"]) and plan["environment"]==p["base_env_sha"]
         and plan["generation"]==p["generation"] and len(list(batch.groups(data)))==12,"inputs")
    for obj,attr,fn in [(u,"entry",entry),(u,"tag",lambda _:tag(k,17)),(u,"BUDGET",batch.TIMEOUT),
                        (c,"tag",tag),(c,"PINS",PINS)]:
        stack.enter_context(patch.object(obj,attr,fn))
    if act=="check":
        print(tag(k,17),batch.TIMEOUT,int(r.active()))
    elif act=="run":
        owner=t.h.owner_dir()
        need(owner.parent==r.N and owner.name.startswith(tag(k,17)+"."),"MAIN")
        start=t.h.start
        def prepare(argv,env,root):
            need(root==owner/"candidate","root")
            with (root/"input.json").open("xb") as f:
                f.write(path.read_bytes())
            return start(argv,env,root)
        with patch.object(t.h,"start",prepare):
            u.serve(t,data,k,pin)
    else:
        need(act=="audit","action")
        c.report(t,data,k,pin,part)


def watch(pin):
    need(not list(r.N.glob("tw225-q*")),"duplicate")
    for k,after in [(32,"audit64-9.json"),(64,"audit32-10.json")]:
        name=tag(k,17)
        prog=[q.PREFIX,"-B",str(HERE/"control225.py")]
        q.log("waiting",tag=name,after=after)
        while True:
            c.ready()
            need(not any((path/"failure.json").exists() for path in (SERIAL,POOL)),"preceding failure")
            if (not (POOL/"terminal.json").is_file() or not (SERIAL/after).is_file()
                    or (r.CONTROL/"tp4.json").exists()):
                time.sleep(10)
                continue
            q.pin(POOL/"audit.json",q.read(POOL/"terminal.json")["audit"])
            need(not list(r.N.glob(name+".*")),"existing owner")
            info=sp.check_output(["npu-smi","info"],text=True,timeout=20)
            if sorted(re.findall(r"No running processes found in NPU ([2345])\s",info))!=list("2345"):
                time.sleep(6)
                continue
            q.checked(HERE,pin)
            cmd=[q.PREFIX,"-B",str(q.ADMIT),"--config",str(r.CFG),"--wait-seconds","60",
                 "tp4",name,"--","timeout","-k","95s",str(batch.TIMEOUT+170)+"s",
                 *prog,"run",pin,str(k)]
            q.log("main",tag=name)
            with (HERE/f"run{k}.log").open("a") as sink:
                result=sp.run(cmd,cwd=r.HOME[k],stdout=sink,stderr=sp.STDOUT)
            owners=list(r.N.glob(name+".*"))
            if result.returncode==75 and not owners:
                time.sleep(8)
                continue
            need(result.returncode==0 and len(owners)==1 and q.read(owners[0]/"exit_code")==0,"terminal")
            break
        q.log("released",owner=owners[0].name)
        raw=sp.check_output([*prog,"audit",pin,str(k)],cwd=r.HOME[k],timeout=300)
        rec=json.loads(raw)
        q.save(HERE/f"audit{k}.json",rec)
        native=rec["versus_AB"][0]
        q.log("diagnostic_only",profile=k,exact=native["exact"],lost=native["frozen_lost"])
        need(native["geometry_exact"] and native["exact"]==384 and not native["frozen_lost"],"investigate mismatch")
        time.sleep(20)


def main(act,pin,k):
    need(HERE.name.startswith("tw225-control.") and HERE.parent==host.NEW and (k,17) in PINS,"scope")
    if act!="prepare":
        q.checked(HERE,pin)
    q.pin(HERE/"control210.py","71695efef2cd9c6b90c1fc2bbd3cbd2c812af094ab7a9f461961deff56b9ecf6")
    q.pin(HERE/"site/q191_gate.py",c.GATE)
    q.checked(SERIAL,"ef553f7137db66527c986a39e869dc516ebb7a143ebc3e8cd546e5ff3fc1e2df")
    q.checked(POOL,"1d817ce22478d1800fa16d537f58962337f8b423c4669e8267b99ba802d80c2d")
    with ExitStack() as stack:
        host.bind(stack,PREV,k)
        if act!="watch":
            return child(stack,act,pin,k)
        ident=dict(folder=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
                   launch=pin,stop=host.STOP,formal=False)
        q.save(host.NEW/"tw225-claim.json",ident)
        q.save(HERE/"identity.json",ident)
        try:
            watch(pin)
            q.save(HERE/"terminal.json",dict(formal=False,lossless=False))
        except BaseException as e:
            q.save(HERE/"failure.json",dict(error=str(e)[:240]))
            raise


if __name__=="__main__":
    os.umask(0o077)
    main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
