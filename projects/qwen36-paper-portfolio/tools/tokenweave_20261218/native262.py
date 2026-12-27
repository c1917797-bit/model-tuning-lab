"""Replay part-122 A and D layouts through native math only."""
from contextlib import ExitStack
from pathlib import Path
import json
import os
import re
import subprocess as sp
import sys
import time
from unittest.mock import patch
from trial211 import (q, r, host, batch, need, HERE, MAIN, PREV, SERIAL, TOOLS,
                      geometry, handoff, ready)
import native191 as base

TRIAL=HERE.parent/"tw212-burst.DpDhqtQl"
PART=MAIN/"32/part-122"
SOURCE="9618f4fcaf6b5905cdc15a7a49967af43363f5427c2c6ba0b40750d2e141e4e0"
D="8987a683e62be8bea729aa1eb4d80ed081fb6105c8da1116161e65fd6e9db4c0"
ORDER=("A","D")


def tag(role):
    return "tw262-q32-122"+role.lower()+"-"+HERE.name.split(".")[-1].lower()


def setup(stack,role,key):
    q.pin(PART/"results.sha256",SOURCE)
    q.pin(TRIAL/"audit32-122.json",D)
    trial=q.read(TRIAL/"audit32-122.json")
    owner=r.N/trial["owner"]
    q.pin(owner/"candidate.sha256",trial["manifest"])
    sp.run(["sha256sum","--quiet","-c","candidate.sha256"],cwd=owner,check=True)
    code=("from review195 import *; import sys; a,b=map(Path,sys.argv[1:]); "
          "check(pair(a,b,read(b/'map.json'),32,122,False)==read(b/'q32-122.result.json'),'sealed')")
    sp.run([q.PREFIX,"-B","-c",code,str(host.JOB),str(MAIN)],cwd=TOOLS,timeout=100,check=True)
    origin=r.N/q.read(PART/"A.score.json")["owner"]/"native"
    ref=owner/"candidate" if role=="D" else origin
    frames=geometry(ref)
    t,data=batch.setup(stack,32,122)
    packets=list(batch.groups(data))
    layout=[]
    for (folder,_,body),frame in zip(packets,frames,strict=True):
        need(body==q.read(ref/folder/"REQUEST.json")==q.read(origin/folder/"REQUEST.json")
             and frame["gap"]==0,"prompts")
        cursor=0
        steps=[]
        for n,c,d,g in frame["prefill"]:
            group=body["prompt"][cursor:cursor+n]
            need(n==len(group)>0 and sum(map(len,group))==c and d<=cursor and d<=g<=2*d,"whole prompts")
            steps.append([base.gate.stamp(p) for p in group])
            cursor+=n
        need(cursor==len(body["prompt"]) and len(steps[0])==1,"packet")
        layout.append(steps)
    need([x["first"] for x in frames]==[15435,15467,15499] and
         [list(map(len,x)) for x in layout]==([[1,29,2],[1,29,2],[1,25]] if role=="D" else [[1,29,2],[1,11,20],[1,22,3]]),"layout")
    layout.append([[base.gate.stamp(batch.barrier(data)["prompt"][0])]])
    stock=q.read(origin/"ENTRY_PLAN.json")
    original_files=base.files
    def files():
        extra={"q262_probe.py":(HERE/"proj262.py").read_bytes(),
               "q262_probe-0.1.dist-info/METADATA":b"Metadata-Version: 2.1\nName: q262-probe\nVersion: 0.1\n",
               "q262_probe-0.1.dist-info/entry_points.txt":b"[vllm.general_plugins]\nq262_probe = q262_probe:register\n"}
        return {**original_files(),**extra}
    stack.enter_context(patch.object(base,"files",files))
    old=base.entry
    def entry(*args):
        p,env=old(*args)
        expected=stock["argv"].copy()
        expected[expected.index("--port")+1]=str(p["port"])
        need(p["argv"]==expected+["--num-gpu-blocks-override","893"] and
             all(p[f]==stock[f] for f in ("generation","base_env_sha","common_window")) and
             "q38_weave" not in env["VLLM_PLUGINS"],"native deployment")
        env["VLLM_PLUGINS"]+=",q262_probe"
        p["plugin_env"]["VLLM_PLUGINS"]=env["VLLM_PLUGINS"]
        p.update(stage="S262-same-admission-native",reference=SOURCE,layout_source=role,
                 packets_used=3,served_rows=90)
        return p,env
    stack.enter_context(patch.object(base,"entry",entry))
    stack.enter_context(patch.object(base,"name",lambda k:tag(role)))
    return t,data,origin,ref,frames,packets,layout


def audit(t,data,origin,ref,frames,packets,layout,role,key):
    owner,=r.N.glob(tag(role)+".*")
    need(q.read(owner/"exit_code")==0,"exit")
    sp.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=owner,check=True)
    root=owner/"diagnostic"
    plan=q.read(root/"ENTRY_PLAN.json")
    need(plan==base.entry(t,data,32,root,plan["port"],key,layout)[0] and
         all((root/"control"/n).read_bytes()==v for n,v in base.files().items()) and
         base.digest(root/"input.json")==plan["plugin_env"]["Q191_INPUT_SHA"],"plan")
    done=q.read(root/"done.json")
    need(q.read(root/"cleanup.json")==dict(pid=done["pid"],server_exit=0) and
         q.read(root/"pid.json")=={n:done[n] for n in ("pid","start_ticks")},"service")
    logs=list(map(json.loads,(root/"admission.jsonl").read_bytes().splitlines()))
    need(len({x["pid"] for x in logs})==1 and
         [(x["packet"],x["step"],x["n"]) for x in logs]==[(i,j,len(group))
              for i,p in enumerate(layout) for j,group in enumerate(p)],"delivery")
    for folder in (ref,root):
        log=(folder/"server.stdout").read_text(errors="replace")
        need(set(re.findall(r"NPU KV cache size:\s+([0-9,]+) tokens",log))==({"654,270"} if folder==origin else {"632,320"}),"cache")
    changed=[]
    differences={}
    actual=geometry(root)
    for (folder,_,body),f,h in zip(packets,frames,actual,strict=True):
        need((h["first"],h["request"])==(f["first"],f["request"]),"packet order")
        _,_,outputs=batch.read_http(root/folder,body,f"tw191-{done['nonce']}-{folder}")
        a,b=[batch.parse(body,q.read(path/folder/"RESPONSE.json")) for path in (origin,ref)]
        for idx,(left,right,test) in enumerate(zip(a,b,outputs,strict=True)):
            j=f["first"]+idx
            if left[0]!=right[0]:
                changed.append(j)
            if right!=test:
                differences[j]=base.difference(right[0],test[0])
    batch.read_http(root/"retirement-barrier",batch.barrier(data),f"tw191-{done['nonce']}-retirement-barrier")
    need(len(changed)==(20 if role=="D" else 0),"reference")
    return dict(owner=owner.name,launch=key,manifest=base.digest(owner/"SHA256SUMS"),role=role,
                original=SOURCE,cache=632320,admissions=len(logs),full_steps=frames==actual,
                exact=90-len(differences),differences=differences,changed=changed,
                reproduced=[i for i in changed if i not in differences],formal=False,lossless=False)


def watch(pin):
    ready()
    need(not list(r.N.glob("tw262-q*")),"duplicate")
    prev=handoff()
    need(prev is None,"finish earlier serial work first")
    for role in ORDER:
        name=tag(role)
        prog=[q.PREFIX,"-B",str(HERE/"native262.py")]
        q.log("waiting",tag=name,previous=prev)
        while True:
            ready()
            cur=handoff()
            if (cur is not None and (not cur or cur==prev)) or (r.CONTROL/"tp4.json").exists():
                time.sleep(4)
                continue
            need(not list(r.N.glob(name+".*")),"existing owner")
            info=sp.check_output(["npu-smi","info"],text=True,timeout=20)
            if sorted(re.findall(r"No running processes found in NPU ([2345])\s",info))!=list("2345"):
                time.sleep(4)
                continue
            q.checked(HERE,pin)
            cmd=[q.PREFIX,"-B",str(q.ADMIT),"--config",str(r.CFG),"--wait-seconds","60",
                 "tp4",name,"--","timeout","-k","95s",str(base.TIME+170)+"s",
                 *prog,"run",pin,role]
            q.log("main",tag=name,after=cur)
            with (HERE/f"run{role}.log").open("a") as sink:
                result=sp.run(cmd,cwd=r.HOME[32],stdout=sink,stderr=sp.STDOUT)
            owners=list(r.N.glob(name+".*"))
            if result.returncode==75 and not owners:
                time.sleep(8)
                continue
            need(result.returncode==0 and len(owners)==1 and q.read(owners[0]/"exit_code")==0,"terminal")
            prev=cur
            break
        q.log("released",owner=owners[0].name)
        raw=sp.check_output([*prog,"audit",pin,role],cwd=r.HOME[32],timeout=300)
        rec=json.loads(raw)
        q.save(HERE/f"audit{role}.json",rec)
        q.log("diagnostic_only",role=role,exact=rec["exact"],steps=rec["full_steps"])
        time.sleep(20)


def main(act,pin,role):
    need(HERE.name.startswith("tw262-native.") and HERE.parent==host.NEW and role in ORDER,"scope")
    q.checked(HERE,pin)
    q.checked(TRIAL,"aef732cf3bd713b026f9881df9c96e935e6a23260b99292e74474e84209bd25e")
    need(q.read(TRIAL/"terminal.json")==dict(formal=False,lossless=False),"S212 closure")
    q.checked(SERIAL,"ef553f7137db66527c986a39e869dc516ebb7a143ebc3e8cd546e5ff3fc1e2df")
    with ExitStack() as stack:
        host.bind(stack,PREV,32)
        if act!="watch":
            need(Path.cwd()==r.HOME[32],"workdir")
            t,data,origin,ref,frames,packets,layout=setup(stack,role,pin)
            if act=="check":
                plan,_=base.entry(t,data,32,Path("/plan/diagnostic"),1,pin,layout)
                print(tag(role),plan["plugin_env"]["Q191_INPUT_SHA"],int(r.active()))
            elif act=="run":
                base.serve(t,data,32,pin,packets,layout)
            else:
                need(act=="audit","action")
                print(json.dumps(audit(t,data,origin,ref,frames,packets,layout,role,pin),sort_keys=True))
            return
        ident=dict(folder=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
                   launch=pin,stop=host.STOP,formal=False)
        q.save(host.NEW/"tw262-claim.json",ident)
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
