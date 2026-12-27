"""Stock prompt submission boundary on a private Unix socket. Diagnostic only."""
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import time
from unittest.mock import patch

from trial212 import (q,r,s,u,host,batch,need,HERE,SERIAL,PREV,ready,geometry,prior,ORDER)
import arrival277 as transport
import trial264 as release

SOURCES={
    "v1/engine/core.py":"268bf40534a853812867ae8e80040f190983cb364b41182b55969aace20c93f5",
    "v1/engine/async_llm.py":"52cbf404f1dbc99c6bebf4a50a7eb18ff842a1f53106a45f365523192d816be1",
    "v1/engine/core_client.py":"fd6ca0cb7499b3086eef2fc57674b7ace56ef1c648f09e92e144b255b79018f8",
    "entrypoints/openai/completion/serving.py":"75d05ddddf303734a078a3e42fcb173fef58ea56da09bc0b5c7525cb9bbbf527",
    "entrypoints/launchers/launcher.py":"6481ff42c76eaed37354db4875c80db429d465781e52d3185b9e876d3ad7e4be",
    "entrypoints/launchers/api_server/routers.py":"c2f1bb2708f44f0fe24f3d8ab8f884c7262e551c6557ebc606263abc4d7b1db1",
    "entrypoints/serve/dev/rlhf/api_router.py":"438831c94338814a0c790910912f9af0efac3704a933102d1a827bce1bc035f5",
    "v1/core/sched/scheduler.py":"c1db45f3bbad3a875dd8638331b8870c4380ac1ab4734265ba5c863833a82884",
}

def sources():
    v=Path("/home/chicaihong/ascend/vllm-ascend030-runtime.ZmIQP1Jk/exact-image-bundle/rootfs/vllm-workspace/vllm/vllm")
    for f,h in SOURCES.items():
        q.pin(v/f,h)
    old=HERE.parent/"tw264-release.I8CVvndZ"
    q.checked(old,"b01ea31ddaa10d72477fe8bbe876417a7531cbeba5d3e35349b4e9b914884af9")
    for f in ("trial264.py","receipt264.py"):
        need((old/f).read_bytes()==(HERE/f).read_bytes(),"release source")


NUM=HERE.parent/"tw225-control.0NchBVPe"
PREV_JOB=HERE.parent/"tw228-path.4DH2L8dC"
ARMS=("A1","A2","B1")


def tag(arm):
    need(arm in ARMS,"arm")
    return "tw277-"+arm.lower()+"-"+HERE.name.split(".")[-1].lower()


def stable(rec):
    return rec["first"]["identical"] and rec["first"]["geometry"]


def owner(arm):
    item,=r.N.glob(tag(arm)+".*")
    need(item.resolve(strict=True)==item and q.read(item/"exit_code")==0,"terminal")
    return item


def report(t,data,arm,part,pin):
    current=owner(arm)
    a=arm.startswith("A")
    root=current/("native" if a else "candidate")
    ep=q.read(root/"ENTRY_PLAN.json")
    if a:
        need(not ep["plugin_env"] and not ep["plugin_hashes"] and not (root/"site").exists(),"A")
        score=batch.audit(t,data,32,"A",current)
    else:
        score=s.audit173.audit(t,data,32,current,host.KEY)
    admission=transport.review(root)
    need(admission["prompts"]==[32,32,26,1],"coverage")
    frames=geometry(root)
    need(len(frames)==3 and len(score["scored"])==90,"coverage")
    ref=q.read(part/"A.score.json")
    orig=r.N/ref["owner"]/"native"
    def diff(other,source):
        baseline=geometry(source)
        need([(p["first"],p["request"]) for p in frames]==[(p["first"],p["request"]) for p in baseline],
             "inputs")
        pairs=list(zip(other["scored"],score["scored"],strict=True))
        need(len(pairs)==90 and all(l["ordinal"]==h["ordinal"] for l,h in pairs),"order")
        return dict(geometry=frames==baseline,identical=all(l==h for l,h in pairs),changed=[l["ordinal"] for l,h in pairs if l["ids"]!=h["ids"]],
                    lost=[l["ordinal"] for l,h in pairs if l["correct"] and not h["correct"]],
                    last_lost=[l["ordinal"] for l,h in pairs if l["last"] and not h["last"]])
    original=diff(ref,orig)
    first=None
    if arm!="A1":
        prev=owner("A1")
        with patch.object(batch,"tag",lambda *args:tag("A1")):
            base=batch.audit(t,data,32,"A",prev)
        need(prev!=current and transport.review(prev/"native")["prompts"]==admission["prompts"],"independent service")
        first=diff(base,prev/"native")
    rec=dict(arm=arm,owner=current.name,launch=pin,reference=ORDER[32,122],admission=admission,
             entry=t.q.digest(root/"ENTRY_PLAN.json"),count=90,correct=score["correct"],tokens=score["tokens"],
             prefill=[[z[0] for z in f["prefill"]] for f in frames],original=original,first=first,
             formal=False,lossless=False)
    rec["audit_proof"]=score["proof"]
    rec["cache_gap"]=[f["gap"] for f in frames]
    rec["wheel"]=None if a else release.WHEEL
    rec["ids_and_grades"]=sha256(json.dumps(score["scored"],sort_keys=True).encode()).hexdigest()
    print(json.dumps(rec,sort_keys=True,allow_nan=False))


def child(stack,act,pin,arm):
    part=prior(32,122)
    t,data=batch.setup(stack,32,122)
    plan=batch.preview(t,data)
    old_plan,_=s.entry(t,data,32,Path("/plan/candidate"),1,host.KEY)
    plan.update(plugins=old_plan["plugin_hashes"],wheel=u.WHEEL,release=host.KEY,mode="measure")
    frozen=q.read(part/"plan.json")
    need(plan==frozen,"plan")
    label=tag(arm)
    native=host.series.entry
    def adjust(p,root):
        need("--uds" not in p["argv"] and "--enable-log-requests" not in p["argv"]
             and not p["profiling"] and not p["formal"],"base service")
        p.update(argv=p["argv"]+transport.options(root),stage="S277-stock-submission",
                 transport="private UDS",diagnostic_only=True,added_env={"VLLM_SERVER_DEV_MODE":"1"},
                 launch=pin)
    def a_entry(t,arm,root,port,data):
        p,assets=native(t,arm,root,port,data)
        adjust(p,root)
        return p,assets
    def b_entry(t,data,k,root,port,key):
        with patch.object(host.series,"entry",native):
            p,env=s.entry(t,data,k,root,port,key)
        adjust(p,root)
        p.update(family="q38_weave-0.2.1",wheel=release.WHEEL)
        need(env["VLLM_PLUGINS"]==t.h.BASE+",q38_weave" and
             env["PYTHONPATH"]==str(release.RELEASE/"site") and p["plugin_hashes"]==release.installed(),"release")
        return p,env
    def measure(*args):
        return release.receipt264.workers(*args,mode="measure")
    for obj,attr,fn in [(batch,"tag",lambda *args:label),(u,"SITE",release.RELEASE/"site"),
                        (u,"WHEEL",release.WHEEL),(u,"installed",release.installed),
                        (u,"entry",b_entry),(u,"tag",lambda _:label),
                        (u,"BUDGET",batch.TIMEOUT),(s.audit173.ranks173,"workers",measure),
                        (host.series,"seconds",lambda _:batch.TIMEOUT),(host.series,"collect",batch.collect),
                        (host.series,"entry",a_entry)]:
        stack.enter_context(patch.object(obj,attr,fn))
    if act=="check":
        a,_=a_entry(t,"A",Path("/plan/native"),1,data)
        b,_=b_entry(t,data,32,Path("/plan/candidate"),1,host.KEY)
        need(a["argv"][:-5]==b["argv"][:-5] and a["argv"][4:6]==["--host","127.0.0.1"] and
             all(a[n]==b[n] for n in ("generation","base_env_sha","added_env","concurrency")),"identical controls")
        print(label,int(r.active()),a["argv"][-5:],b["wheel"])
        return
    if act=="run":
        transport.configure(stack,t,batch)
        ready()
        own=t.h.owner_dir()
        need(own.parent==r.N and own.name.startswith(label+"."),"MAIN")
        if arm.startswith("A"):
            host.series.run(t,"A",data)
        else:
            u.serve(t,data,32,host.KEY)
    else:
        need(act=="audit","action")
        report(t,data,arm,part,pin)


def once(pin,arm):
    label=tag(arm)
    prog=[q.PREFIX,"-B",str(HERE/"control277.py")]
    while True:
        ready()
        need(not any((x/"failure.json").exists() for x in (NUM,SERIAL)),"priority failure")
        if not all((x/"terminal.json").is_file() for x in (NUM,SERIAL)) or (r.CONTROL/"tp4.json").exists():
            time.sleep(15)
            continue
        need(q.read(NUM/"terminal.json")==dict(formal=False,lossless=False) and
             q.read(SERIAL/"terminal.json")==dict(formal=False,reason="serial-collected-review-required"),
             "priority closure")
        need(not list(r.N.glob(label+".*")),"owner")
        info=sp.check_output(["npu-smi","info"],text=True,timeout=20)
        if sorted(re.findall(r"No running processes found in NPU ([2345])\s",info))!=list("2345"):
            time.sleep(6)
            continue
        q.checked(HERE,pin)
        cmd=[q.PREFIX,"-B",str(q.ADMIT),"--config",str(r.CFG),"--wait-seconds","60",
             "tp4",label,"--","timeout","-k","95s",str(batch.TIMEOUT+170)+"s",*prog,"run",pin,arm]
        q.log("main",tag=label)
        with (HERE/f"{arm}.log").open("a") as sink:
            ret=sp.run(cmd,cwd=r.HOME[32],stdout=sink,stderr=sp.STDOUT)
        owners=list(r.N.glob(label+".*"))
        if ret.returncode==75 and not owners:
            time.sleep(8)
            continue
        need(ret.returncode==0 and len(owners)==1 and q.read(owners[0]/"exit_code")==0,"terminal")
        break
    q.log("released",owner=owners[0].name)
    raw=sp.check_output([*prog,"audit",pin,arm],cwd=r.HOME[32],timeout=300)
    rec=json.loads(raw)
    q.save(HERE/f"{arm}.json",rec)
    q.log("observed",arm=arm,original=len(rec["original"]["changed"]),
          vs_first=None if not rec["first"] else len(rec["first"]["changed"]))
    return rec


def main(act,pin,arm=None):
    need(HERE.name.startswith("tw277-uds.") and HERE.parent==host.NEW,"scope")
    q.checked(HERE,pin)
    sources()
    q.checked(PREV_JOB,"8011c513246d2cb8c8e4ef5c9b502f61284a9b1b5abd12a9bf519cd6c239dbcd")
    need(q.read(PREV_JOB/"terminal.json")==dict(formal=False,lossless=False)
         and sha256((PREV_JOB/"audit.json").read_bytes()).hexdigest()=="2a9b61e9a978e2a186cc7068e9f09e12e6affb3ad92ee464631db904fd54ee4d",
         "priority closure")
    for f in ("trial211.py","trial212.py"):
        need((PREV_JOB/f).read_bytes()==(HERE/f).read_bytes(),"base")
    with ExitStack() as stack:
        host.bind(stack,PREV,32)
        if act!="watch":
            return child(stack,act,pin,arm)
        need(not list(r.N.glob("tw277-??-*")),"duplicate")
        control=HERE.parent/"tw262-native.sb9ZtsYY"
        q.checked(control,"0b68acb68d9335f933f4cc2293d3e97a895033892f448324c561b0ca0e47249a")
        need(q.read(control/"terminal.json")==dict(formal=False,lossless=False),"S262 closure")
        ident=dict(folder=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
                   launch=pin,stop=host.STOP,formal=False)
        q.save(host.NEW/"tw277-claim.json",ident)
        q.save(HERE/"identity.json",ident)
        try:
            for a in ARMS:
                rec=once(pin,a)
                if a=="A2" and not stable(rec):
                    break
                if a!="B1":
                    time.sleep(20)
            q.save(HERE/"terminal.json",dict(formal=False,lossless=False,last=a,matched=stable(rec)))
        except BaseException as e:
            q.save(HERE/"failure.json",dict(error=str(e)[:240]))
            raise


if __name__=="__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
