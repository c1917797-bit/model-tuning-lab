"""S210: verify Q32 supplemental responses with the sealed native admission."""
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import time
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
MAIN=HERE.parent/"tw195-resume.4gXHL2fW"
sys.path.insert(0,str(MAIN))
import resume195 as host
from resume195 import q,r,need,s,u,batch
TOOLS=q.R.parent.parent/"model-tuning-lab/projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
PREV="f6b5758e8d1f7819f2dcbbd80ecdde55df389afb50abfc9f013b8e5b10d0b434"
CTRL=HERE.parent.parent/"e2e-48h-20261226T102424Z.2xVT5rEr/tw202-pairs.control207.vjNGAcT1"
FILL=HERE.parent/"tw200-fill.Sf0MITCl"
GATE="d89ecfe51796a133295eb68809060e75b3ff3181a4c376151755034e70a9d055"
PINS={(32,14):"0b0e602fd390a753875cf3288a51745b65f81baa8a77ac57792567dd1e453f5d"}


def tag(k,i):
    return f"tw210-q{k}-{i}-"+HERE.name.split(".")[-1].lower()


def instructions(data,part):
    root=host.OLD/q.read(part/"A.score.json")["owner"]/"native"
    frames=geometry(root)
    plan=[]
    cache=set()
    for (name,_,body),frame in zip(batch.groups(data),frames,strict=True):
        need(body==q.read(root/name/"REQUEST.json"),"wire")
        p=body["prompt"]
        fresh=[]
        for prompt in p:
            need(0<len(prompt)<1792,"unsupported block count")
            prefix=tuple(prompt[:896])
            hit=len(prompt)>896 and prefix in cache
            fresh.append(len(prompt)-896*int(hit))
            if len(prompt)>896:
                cache.add(prefix)
        need(sum(map(len,p))-sum(fresh)==frame["gap"],"cache drift")
        cursor=0
        pending=0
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
            steps.append([sha256(json.dumps(z,separators=(",",":")).encode()).hexdigest()
                          for z in p[cursor:end]])
            cursor=end
        need(cursor==len(p) and not pending,"coverage")
        plan.append(steps)
    plan.append([[plan[0][0][0]]])
    return plan


def admission(k,i):
    return HERE/f"input-{k}-{i}.json"


def entry(t,data,k,root,port,key):
    p,env=s.entry(t,data,k,root,port,key)
    extra=dict(PYTHONPATH=str(HERE/"site")+os.pathsep+str(u.SITE),
               VLLM_PLUGINS=env["VLLM_PLUGINS"]+",q191_gate",Q191_CONTROL=str(root),
               Q191_INPUT_SHA=sha256(admission(k,data[-1]).read_bytes()).hexdigest(),Q38_WEAVE_MODE="verify")
    env.update(extra)
    p["plugin_env"].update(extra)
    p.update(stage="S210-input-control",diagnostic_only=True,controlled=True,admission_manifest=key)
    return p,env


def geometry(root):
    code="from align192 import geometry; from pathlib import Path; import sys,json; print(json.dumps(geometry(Path(sys.argv[1]))))"
    return json.loads(sp.check_output([q.PREFIX,"-B","-c",code,str(root)],cwd=TOOLS,timeout=60))


def report(t,data,k,key,part):
    i=data[-1]
    owner,=r.N.glob(tag(k,i)+".*")
    root=owner/"candidate"
    score=s.audit173.audit(t,data,k,owner,key)
    trace=[json.loads(line) for line in (root/"admission.jsonl").read_text().splitlines()]
    source=admission(k,i)
    need(source.read_bytes()==(root/"input.json").read_bytes(),"admission plan")
    expected=[(x,y,len(group)) for x,packet in enumerate(q.read(source)) for y,group in enumerate(packet)]
    need([(e["packet"],e["step"],e["n"]) for e in trace]==expected and
         len({e["pid"] for e in trace})==1,"activity")
    frames=geometry(root)
    need(len(frames)==len(q.read(source))-1,"geometry")
    matches=[]
    for arm,role in (("A","native"),("B","candidate")):
        ref=q.read(part/(arm+".score.json"))
        source=geometry((host.OLD if arm=="A" else r.N)/ref["owner"]/role)
        need([x["request"] for x in frames]==[x["request"] for x in source],"inputs")
        same=[a["prefill"]==b["prefill"] and a["gap"]==b["gap"] for a,b in zip(frames,source,strict=True)]
        pairs=list(zip(ref["scored"],score["scored"],strict=True))
        need(len(pairs)==data[5]["count"] and all(x["ordinal"]==y["ordinal"] for x,y in pairs),"order")
        matches.append(dict(arm=arm,prefill_matches=same,geometry_exact=frames==source,exact=sum(x["ids"]==y["ids"] for x,y in pairs),
          different=[x["ordinal"] for x,y in pairs if x["ids"]!=y["ids"]],
          frozen_lost=[x["ordinal"] for x,y in pairs if x["correct"] and not y["correct"]],
          last_lost=[x["ordinal"] for x,y in pairs if x["last"] and not y["last"]]))
    print(json.dumps(dict(owner=owner.name,reference=PINS[k,i],index=i,profile=k,launch=key,
         manifest=t.q.digest(owner/"candidate.sha256"),proof=score["proof"],tokens=score["tokens"],
         admissions=len(trace),versus_AB=matches,formal=False,lossless=False),sort_keys=True))


def child(stack,act,pin,k,i):
    part=FILL/str(k)/f"part-{i:03d}"
    q.pin(part/"results.sha256",PINS[k,i])
    code=("from review200 import *; job=Path(sys.argv[1]); "
          "m=read(job.parent/'tw195-resume.4gXHL2fW/map.json'); "
          "check(catalog187.packet_digest(m)==catalog187.EXPECTED,'map'); "
          "rec=supplement(job,job.parent.parent/OLD/catalog187.JOB,m,32,14); "
          "check(rec['frozen_lost']==[1731],'unverified loss')")
    sp.run([q.PREFIX,"-B","-c",code,str(FILL)],cwd=TOOLS,timeout=100,check=True)
    t,data=batch.setup(stack,k,i)
    plan=batch.preview(t,data)
    release,_=s.entry(t,data,k,Path("/plan/candidate"),1,host.KEY)
    plan.update(plugins=release["plugin_hashes"],wheel=u.WHEEL,release=host.KEY,mode="measure",
                baseline=t.q.digest(host.OLD/"tw170-batch.8gufva77/32/part-014/results.sha256"),
                supplement="d9228ac7b74c054b14828ada4890336bf2fc881be8951ff89000fe3dcf776b6e")
    need(plan==q.read(part/"plan.json"),"deployment")
    layout=instructions(data,part)
    path=admission(k,i)
    if act=="prepare":
        q.save(path,layout)
        print(k,i,[list(map(len,x)) for x in layout])
        return
    need(q.read(path)==layout,"plan")
    p,_=entry(t,data,k,Path("/plan/candidate"),1,pin)
    need(plan["argv"]==data[2].C.digest(p["argv"]) and plan["environment"]==p["base_env_sha"]
         and plan["generation"]==p["generation"] and len(list(batch.groups(data)))==len(layout)-1,"inputs")
    for obj,attr,fn in [(u,"entry",entry),(u,"tag",lambda _:tag(k,i)),(u,"BUDGET",batch.TIMEOUT)]:
        stack.enter_context(patch.object(obj,attr,fn))
    if act=="check":
        print(tag(k,i),batch.TIMEOUT,int(r.active()))
    elif act=="run":
        owner=t.h.owner_dir()
        need(owner.parent==r.N and owner.name.startswith(tag(k,i)+"."),"MAIN")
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
        report(t,data,k,pin,part)


def handoff():
    for path in (MAIN,FILL):
        need(not (path/"failure.json").exists(),"priority queue")
        if (path/"terminal.json").is_file():
            continue
        for line in reversed((path/"queue.log").read_text().splitlines()):
            if line.startswith("{") and '"event": "released"' in line:
                return json.loads(line)["owner"]
        return ""
    return None


def ready():
    need(r.active()>batch.TIMEOUT+480 and shutil.disk_usage(HERE).free>10*1024**3,"budget")
    need(not (CTRL/"failure.json").exists(),"control failed")


def watch(pin):
    ready()
    need(not list(r.N.glob("tw210-q*")),"duplicate")
    q.log("await_controls",until=host.STOP)
    while not (CTRL/"terminal.json").is_file():
        ready()
        time.sleep(15)
    need(q.read(CTRL/"terminal.json")["reason"] in ("completed","investigate"),"receipt")
    prev=handoff()
    need(prev and prev.startswith("tw200-q64-014b."),"missed handoff")
    for k,i in PINS:
        name=tag(k,i)
        prog=[q.PREFIX,"-B",str(HERE/"control210.py")]
        q.log("waiting",tag=name,previous=prev)
        while True:
            ready()
            cur=handoff()
            need(cur is not None and (cur==prev or cur.startswith("tw200-q32-017b.")),"missed handoff")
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
                 "tp4",name,"--","timeout","-k","95s",str(batch.TIMEOUT+170)+"s",
                 *prog,"run",pin,str(k),str(i)]
            q.log("main",tag=name,after=cur)
            with (HERE/f"run{k}-{i}.log").open("a") as sink:
                result=sp.run(cmd,cwd=r.HOME[k],stdout=sink,stderr=sp.STDOUT)
            owners=list(r.N.glob(name+".*"))
            if result.returncode==75 and not owners:
                time.sleep(8)
                continue
            need(result.returncode==0 and len(owners)==1 and q.read(owners[0]/"exit_code")==0,"terminal")
            prev=cur
            break
        q.log("released",owner=owners[0].name)
        raw=sp.check_output([*prog,"audit",pin,str(k),str(i)],cwd=r.HOME[k],timeout=300)
        rec=json.loads(raw)
        q.save(HERE/f"audit{k}-{i}.json",rec)
        q.log("diagnostic_only",profile=k,index=i,exact=rec["versus_AB"][0]["exact"],
              lost=rec["versus_AB"][0]["frozen_lost"])
        time.sleep(20)


def main(act,pin,k,i):
    need(HERE.name.startswith("tw210-control.") and HERE.parent==host.NEW and (k,i) in PINS,"scope")
    if act!="prepare":
        q.checked(HERE,pin)
    q.pin(HERE/"site/q191_gate.py",GATE)
    with ExitStack() as stack:
        host.bind(stack,PREV,k)
        if act!="watch":
            return child(stack,act,pin,k,i)
        ident=dict(folder=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
                   launch=pin,stop=host.STOP,formal=False)
        q.save(host.NEW/"tw210-claim.json",ident)
        q.save(HERE/"identity.json",ident)
        try:
            watch(pin)
            q.save(HERE/"terminal.json",dict(formal=False,lossless=False))
        except BaseException as e:
            q.save(HERE/"failure.json",dict(error=str(e)[:240]))
            raise


if __name__=="__main__":
    os.umask(0o077)
    main(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
