"""Input-only native controls for unexplained original B outputs. Diagnostic only."""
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
                      geometry, ready)
import native191 as base


SOURCES={
    "64-17":(64,17,"9e734a78e12e04f8e31d680136d63d09832fc0fe16c654bf94dc97596cd9e74e",123),
    "32-14":(32,14,"0b0e602fd390a753875cf3288a51745b65f81baa8a77ac57792567dd1e453f5d",15),
    "32-116":(32,116,"b2b48b64690060db4e76ecc4397f97a0a1f6f6284560f648f5cc9bb8a47d9f64",28),
    "64-116":(64,116,"4885eb7baf863e67d9ee5d06e6198bdd47f1b6928126a57a1b6a6fdcf8be5b75",26),
    "32-17":(32,17,"a368d1558d5cbe679c69204df9dd1046b141eee6bc2f944fd8b9141f7f8f164d",64),
    "32-104":(32,104,"b030240bd608ddf7fe1d8c234c19c02b8a93338a87be3fcbf77a1210a6b23c91",30),
}
ORDER=tuple(SOURCES)


def tag(role):
    return "tw232-"+role+"-"+HERE.name.split(".")[-1].lower()


def setup(stack,role,key):
    k,i,source,_=SOURCES[role]
    part=(host.NEW/"tw200-fill.Sf0MITCl" if i<20 else MAIN)/str(k)/f"part-{i:03d}"
    q.pin(part/"results.sha256",source)
    script=("from read170 import manifest; from q64_audit import read,check; import sys; "
            "from pathlib import Path; f=Path(sys.argv[1]); "
            "check(manifest(f,[read(f/(a+'.score.json'))['owner'] for a in 'AB'])==sys.argv[2],'manifest')")
    sp.run([q.PREFIX,"-B","-c",script,str(part),source],cwd=TOOLS,timeout=100,check=True)
    origin=(host.OLD if i<20 else r.N)/q.read(part/"A.score.json")["owner"]/"native"
    ref=r.N/q.read(part/"B.score.json")["owner"]/"candidate"
    frames=geometry(ref)
    t,data=batch.setup(stack,k,i)
    packets=list(batch.groups(data))
    layout=[]
    cache=set()
    for (folder,_,body),frame in zip(packets,frames,strict=True):
        need(body==q.read(ref/folder/"REQUEST.json")==q.read(origin/folder/"REQUEST.json"),"prompts")
        p=body["prompt"]
        fresh=[]
        for prompt in p:
            need(0<len(prompt)<k*1024,"length")
            blocks=[tuple(prompt[:m]) for m in range(896,len(prompt),896)]
            cached=max((len(pfx) for pfx in blocks if pfx in cache),default=0)
            fresh.append(len(prompt)-cached)
            cache.update(blocks)
        need(sum(map(len,p))-sum(fresh)==frame["gap"],"cache drift")
        if i==104:
            # Several long rows can continue in the same step. In this trial
            # preserve the first poll, then let stock chunking decide the rest.
            n,c,d,g=frame["prefill"][0]
            need(0<n<len(p) and d==g==0 and 0<c<=sum(fresh[:n]),"first poll")
            layout.append([[base.gate.stamp(z) for z in v] for v in (p[:n],p[n:])])
            continue
        cursor=pending=0
        steps=[]
        for n,c,d,g in frame["prefill"]:
            count=n-int(pending>0)
            end=cursor+count
            need(0<count and end<=len(p) and 0<=d<=cursor and d<=g<=2*d,"step")
            total=pending+sum(fresh[cursor:end])
            if total==c:
                pending=0
            else:
                need(cursor==0 and count==1 and total>896 and c==896 and d==0,"split")
                pending=total-c
            steps.append([base.gate.stamp(z) for z in p[cursor:end]])
            cursor=end
        need(cursor==len(p)==32 and not pending,"coverage")
        layout.append(steps)
    need(len(layout)==12,"whole shard")
    layout.append([[base.gate.stamp(batch.barrier(data)["prompt"][0])]])
    stock=q.read(origin/"ENTRY_PLAN.json")
    old=base.entry
    def entry(*args):
        p,env=old(*args)
        expected=stock["argv"].copy()
        expected[expected.index("--port")+1]=str(p["port"])
        need(p["argv"]==expected+["--num-gpu-blocks-override",str(base.POOL[k][0])] and
             all(p[f]==stock[f] for f in ("generation","base_env_sha")) and
             "q38_weave" not in env["VLLM_PLUGINS"],"native deployment")
        p.update(stage="S232-same-admission-native",reference=source,layout_source=role,
                 packets_used=12,served_rows=384)
        return p,env
    stack.enter_context(patch.object(base,"entry",entry))
    stack.enter_context(patch.object(base,"name",lambda k:tag(role)))
    return t,data,origin,ref,frames,packets,layout


def audit(t,data,origin,ref,frames,packets,layout,role,key):
    k,_,source,count=SOURCES[role]
    owner,=r.N.glob(tag(role)+".*")
    need(q.read(owner/"exit_code")==0,"exit")
    sp.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=owner,check=True)
    root=owner/"diagnostic"
    plan=q.read(root/"ENTRY_PLAN.json")
    need(plan==base.entry(t,data,k,root,plan["port"],key,layout)[0] and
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
        need(set(re.findall(r"NPU KV cache size:\s+([0-9,]+) tokens",log))=={format(base.POOL[k][1],",")},"cache")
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
    need(len(changed)==count,"reference")
    return dict(owner=owner.name,launch=key,manifest=base.digest(owner/"SHA256SUMS"),role=role,
                original=source,cache=base.POOL[k][1],admissions=len(logs),full_steps=frames==actual,
                exact=384-len(differences),differences=differences,changed=changed,
                reproduced=[i for i in changed if i not in differences],formal=False,lossless=False)



def watch(pin):
    ready()
    need(not list(r.N.glob("tw232-*-*")),"duplicate")
    for role in ORDER:
        k=SOURCES[role][0]
        name=tag(role)
        prog=[q.PREFIX,"-B",str(HERE/"native232.py")]
        q.log("waiting",tag=name)
        while True:
            ready()
            if (r.CONTROL/"tp4.json").exists():
                time.sleep(6)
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
            q.log("main",tag=name)
            with (HERE/f"run{role}.log").open("a") as sink:
                result=sp.run(cmd,cwd=r.HOME[k],stdout=sink,stderr=sp.STDOUT)
            owners=list(r.N.glob(name+".*"))
            if result.returncode==75 and not owners:
                time.sleep(8)
                continue
            need(result.returncode==0 and len(owners)==1 and q.read(owners[0]/"exit_code")==0,"terminal")
            break
        q.log("released",owner=owners[0].name)
        raw=sp.check_output([*prog,"audit",pin,role],cwd=r.HOME[k],timeout=300)
        rec=json.loads(raw)
        q.save(HERE/f"audit{role}.json",rec)
        q.log("diagnostic_only",role=role,exact=rec["exact"],steps=rec["full_steps"])
        need(rec["full_steps"] and rec["exact"]==384,"divergence")
        if role!=ORDER[-1]:
            time.sleep(20)


def main(act,pin,role=None):
    need(HERE.name.startswith("tw232-native.") and HERE.parent==host.NEW,"scope")
    q.checked(HERE,pin)
    need(q.read(SERIAL/"terminal.json")==dict(formal=False,reason="serial-collected-review-required"),"serial closure")
    k=SOURCES[role][0] if act!="watch" else 32
    with ExitStack() as stack:
        host.bind(stack,PREV,k)
        if act!="watch":
            need(Path.cwd()==r.HOME[k],"workdir")
            t,data,origin,ref,frames,packets,layout=setup(stack,role,pin)
            if act=="check":
                plan,_=base.entry(t,data,k,Path("/plan/diagnostic"),1,pin,layout)
                print(tag(role),plan["plugin_env"]["Q191_INPUT_SHA"],int(r.active()))
            elif act=="run":
                base.serve(t,data,k,pin,packets,layout)
            else:
                need(act=="audit","action")
                print(json.dumps(audit(t,data,origin,ref,frames,packets,layout,role,pin),sort_keys=True))
            return
        ident=dict(folder=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
                   launch=pin,stop=host.STOP,formal=False)
        q.save(host.NEW/"tw232-claim.json",ident)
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
