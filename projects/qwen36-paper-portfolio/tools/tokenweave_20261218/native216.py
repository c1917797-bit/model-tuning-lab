"""Replay the two non-native part-071 admission layouts through native math only."""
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
PART=host.JOB/"32/part-071"
SOURCE="3bb1b488c1a58faf9a05f752aad76108486b4b0e7577be94d7dee1d60d6d7ed3"
D="878bf2eff7068eda54eef35e9eb3b065718bdeed0821c71a5460a703ea5db441"
ORDER=("D","B")


def tag(role):
    return "tw216-q32-071"+role.lower()+"-"+HERE.name.split(".")[-1].lower()


def setup(stack,role,key):
    q.pin(PART/"results.sha256",SOURCE)
    q.pin(TRIAL/"audit32-71.json",D)
    trial=q.read(TRIAL/"audit32-71.json")
    owner=r.N/trial["owner"]
    q.pin(owner/"candidate.sha256",trial["manifest"])
    sp.run(["sha256sum","--quiet","-c","candidate.sha256"],cwd=owner,check=True)
    sp.run([q.PREFIX,"-B","pair186.py",str(host.JOB),"32","71",SOURCE],
           cwd=TOOLS,stdout=sp.DEVNULL,timeout=100,check=True)
    origin=host.OLD/q.read(PART/"A.score.json")["owner"]/"native"
    ref=owner/"candidate" if role=="D" else host.OLD/q.read(PART/"B.score.json")["owner"]/"candidate"
    frames=geometry(ref)
    t,data=batch.setup(stack,32,71)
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
    need([x["first"] for x in frames]==list(range(8907,9291,32)) and
         all(len(g)==3 and sum(map(len,g))==32 for g in layout),"layout")
    layout.append([[base.gate.stamp(batch.barrier(data)["prompt"][0])]])
    stock=q.read(origin/"ENTRY_PLAN.json")
    old=base.entry
    def entry(*args):
        p,env=old(*args)
        expected=stock["argv"].copy()
        expected[expected.index("--port")+1]=str(p["port"])
        need(p["argv"]==expected+["--num-gpu-blocks-override","893"] and
             all(p[f]==stock[f] for f in ("generation","base_env_sha")) and
             stock["common_window"]==q.read(host.NEW/"window.json")["previous_window"] and
             p["common_window"]==host.W and
             "q38_weave" not in env["VLLM_PLUGINS"],"native deployment")
        p.update(stage="S216-same-admission-native",reference=SOURCE,layout_source=role,
                 packets_used=12,served_rows=384)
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
        need(set(re.findall(r"NPU KV cache size:\s+([0-9,]+) tokens",log))=={"632,320"},"cache")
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
    need(len(changed)==(18 if role=="D" else 21),"reference")
    return dict(owner=owner.name,launch=key,manifest=base.digest(owner/"SHA256SUMS"),role=role,
                original=SOURCE,cache=632320,admissions=len(logs),full_steps=frames==actual,
                exact=384-len(differences),differences=differences,changed=changed,
                reproduced=[i for i in changed if i not in differences],formal=False,lossless=False)


def watch(pin):
    ready()
    need(not list(r.N.glob("tw216-q*")),"duplicate")
    prev=handoff()
    need(prev and prev.startswith("tw209-"),"serial handoff")
    for role in ORDER:
        name=tag(role)
        prog=[q.PREFIX,"-B",str(HERE/"native216.py")]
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
    need(HERE.name.startswith("tw216-native.") and HERE.parent==host.NEW and role in ORDER,"scope")
    q.checked(HERE,pin)
    previous=host.NEW/"tw215-native.mrwEzs3X"
    q.checked(previous,"9c3abc0ee3a75b71e124c24b88efe1bb27fb5d482bbeca2076c5ed7bedfe58bf")
    need(q.read(previous/"terminal.json")==dict(formal=False,lossless=False),"S215 closure")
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
        q.save(host.NEW/"tw216-claim.json",ident)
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
