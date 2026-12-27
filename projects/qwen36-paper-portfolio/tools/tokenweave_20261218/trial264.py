"""Two missing free 64K release checks. Keep the two original native services."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import time
from unittest.mock import patch

import trial212 as prior
from trial212 import base, q, r, s, u, host, batch, need, HERE, PREV, ready, geometry


REF=HERE.parent/"tw229-place.SKKQs4KD"
PIN="614fb1d2ab1515c48c6212837cbf61ca2bc70f47ce5aa81c8dc63c830bf56943"
PROG=[q.PREFIX,"-B",str(HERE/"trial264.py")]
STAGES=(17,116)
CLAIM=HERE.parent/"tw264-claim.json"


def name(k,i):
    need(k==64 and i in STAGES, "arm")
    return f"tw264-q64-{i:03d}-"+HERE.name.split(".")[-1].lower()


from hashlib import sha256
import zipfile
import receipt264

RELEASE=HERE.parent.parent/"e2e-48h-20261226T102424Z.2xVT5rEr/tw202-pairs.m252.ktQkzmg5"
BINDING="0b7342403f0f157fd4031127bcf41576d94c74ecbdb554a7f30d3a1792db4fab"
WHEEL="fa3580638bbbad3f7f1d4d071dede8bba107485fcb0fabcd60d7852bed1eda93"
OLD=s.entry
PINS={17:base.PINS[64],116:prior.ORDER[64,116]}


def installed():
    q.checked(RELEASE,BINDING)
    need((HERE/"receipt264.py").read_bytes()==(RELEASE/"ranks173.py").read_bytes(),"rank reader")
    path=prior.TOOLS.parent.parent/"plugin/q38_weave/wheels/q38_weave-0.2.1-py3-none-any.whl"
    q.pin(path,WHEEL)
    with zipfile.ZipFile(path) as z:
        hashes={n:sha256(z.read(n)).hexdigest() for n in z.namelist()
                if n.endswith((".py","entry_points.txt","METADATA"))}
    site=RELEASE/"site"
    need(site.resolve(strict=True)==site and len(hashes)==9,"distribution")
    for p in site.rglob("*"):
        need(not p.is_symlink() and (p.is_dir() or str(p.relative_to(site)) in hashes
             or (p.parent.name=="q38_weave-0.2.1.dist-info" and p.name in
             {"WHEEL","INSTALLER","RECORD","REQUESTED","top_level.txt","direct_url.json"})),"extra file")
    for n,h in hashes.items():
        q.pin(site/n,h)
    return hashes


def entry(t,data,k,root,port,key):
    p,env=OLD(t,data,k,root,port,key)
    need(k==64 and env["VLLM_PLUGINS"]==t.h.BASE+",q38_weave" and env["Q38_WEAVE_MODE"]=="measure"
         and env["PYTHONPATH"]==str(RELEASE/"site") and p["wheel"]==WHEEL
         and "--num-gpu-blocks-override" not in p["argv"] and not p["profiling"],"release")
    p.update(stage="S264-Q64-MMLU-free-recheck",family="q38_weave-0.2.1",
             diagnostic_only=True,reference=PINS[data[-1]],full_complete=False)
    return p,env


def workers(root,k,hashes):
    proof=receipt264.workers(root,k,hashes,"measure")
    text=(root/"server.stdout").read_text(errors="replace")
    guard=[json.loads(line.split("weave-post-guard ",1)[1])
           for line in text.splitlines() if "weave-post-guard " in line]
    need(len(guard)==4 and {row["pid"] for row in guard}==set(proof["pids"])
         and all(row["probe"]==945<<20 and row["before"]>=953<<20 and
                 row["before"]>row["during"]<row["released"] for row in guard),"cold guard")
    need("Overriding num_gpu_blocks" not in text and "weave-post-guard241" not in text,"unexpected hooks")
    pool,={int(v.replace(",","")) for v in re.findall(r"NPU KV cache size:\s+([0-9,]+) tokens",text)}
    return dict(proof,guard=guard,cache_tokens=pool)


def child(stack,act,pin,i):
    k=64
    prior.ORDER[64,17]=PINS[17]
    part=prior.prior(k,i)
    t,data=batch.setup(stack,k,i)
    plan=batch.preview(t,data)
    release,_=OLD(t,data,k,Path("/plan/candidate"),1,host.KEY)
    plan.update(plugins=release["plugin_hashes"],wheel=u.WHEEL,release=host.KEY,mode="measure")
    if i==17:
        plan.update(baseline=t.q.digest(host.OLD/"tw170-batch.8gufva77/64/part-017/results.sha256"),
                    supplement="d9228ac7b74c054b14828ada4890336bf2fc881be8951ff89000fe3dcf776b6e")
    need(plan==q.read(part/"plan.json") and len(list(batch.groups(data)))==12,"original deployment")
    for obj,attr,fn in [(u,"SITE",RELEASE/"site"),(u,"WHEEL",WHEEL),(u,"installed",installed),
                        (u,"entry",entry),(u,"tag",lambda _:name(k,i)),(u,"BUDGET",batch.TIMEOUT),
                        (s.audit173.ranks173,"workers",workers)]:
        stack.enter_context(patch.object(obj,attr,fn))
    new,_=entry(t,data,k,Path("/plan/candidate"),1,pin)
    need(plan["argv"]==data[2].C.digest(new["argv"]) and plan["environment"]==new["base_env_sha"]
         and plan["generation"]==new["generation"] and new["common_window"]==host.W
         and new["plugin_hashes"]!=plan["plugins"] and new["wheel"]!=plan["wheel"],"comparison")
    if act=="check":
        print(name(k,i),batch.TIMEOUT,int(r.active()),WHEEL)
    elif act=="run":
        u.serve(t,data,k,pin)
    else:
        need(act=="audit","action")
        report(t,data,k,i,pin,part)


def report(t,data,k,i,key,part):
    owner,=r.N.glob(name(k,i)+".*")
    root=owner/"candidate"
    score=s.audit173.audit(t,data,k,owner,key)
    frames=geometry(root)
    need(len(frames)==12 and len(score["scored"])==384,"coverage")
    matches=[]
    refs=[]
    for arm,role in (("A","native"),("B","candidate")):
        ref=q.read(part/(arm+".score.json"))
        refs.append(ref["scored"])
        home=host.OLD if i==17 and arm=="A" else r.N
        source=geometry(home/ref["owner"]/role)
        need([(x["first"],x["request"]) for x in frames]==[(x["first"],x["request"]) for x in source],"inputs")
        pairs=list(zip(ref["scored"],score["scored"],strict=True))
        need(len(pairs)==data[5]["count"] and all(a["ordinal"]==b["ordinal"] for a,b in pairs),"order")
        matches.append(dict(arm=arm,exact=sum(a["ids"]==b["ids"] for a,b in pairs),
             different=[a["ordinal"] for a,b in pairs if a["ids"]!=b["ids"]],
             frozen_lost=[a["ordinal"] for a,b in pairs if a["correct"] and not b["correct"]],
             frozen_gain=[a["ordinal"] for a,b in pairs if not a["correct"] and b["correct"]],
             last_lost=[a["ordinal"] for a,b in pairs if a["last"] and not b["last"]],
             prefill=[[p[0] for p in x["prefill"]] for x in source]))
    a,b=refs
    original={x["ordinal"] for x,y in zip(a,b,strict=True) if x["ids"]!=y["ids"]}
    observed=set(matches[0]["different"])
    targets={x["ordinal"] for x,y in zip(a,b,strict=True) if x["correct"] and not y["correct"]}
    need(targets and targets<=original,"loss binding")
    print(json.dumps(dict(owner=owner.name,reference=prior.ORDER[k,i],profile=k,index=i,launch=key,
         manifest=t.q.digest(owner/"candidate.sha256"),proof=score["proof"],tokens=score["tokens"],
         wheel=WHEEL,step_exact=[frames==geometry((host.OLD if i==17 and arm=="A" else r.N)/
             q.read(part/(arm+".score.json"))["owner"]/folder) for arm,folder in (("A","native"),("B","candidate"))],
         prefill=[[p[0] for p in x["prefill"]] for x in frames],
         recovered=len(original-observed),introduced=len(observed-original),
         unresolved=len(original&observed),targets_exact=sorted(targets-observed),
         correct=[sum(bool(e["correct"]) for e in rows) for rows in [a,b,score["scored"]]],
         versus_AB=matches,formal=False,lossless=False),sort_keys=True))


def run_stage(pin,i):
    label=name(64,i)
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
             *PROG,"run",pin,str(i)]
        q.log("main",tag=label)
        with (HERE/f"run-{i}.log").open("a") as sink:
            ret=sp.run(cmd,cwd=r.HOME[64],stdout=sink,stderr=sp.STDOUT)
        paths=list(r.N.glob(label+".*"))
        if ret.returncode==75 and not paths:
            time.sleep(6)
            continue
        need(ret.returncode==0 and len(paths)==1 and q.read(paths[0]/"exit_code")==0,"terminal")
        break
    q.log("released",owner=paths[0].name)
    result=json.loads(sp.check_output([*PROG,"audit",pin,str(i)],cwd=r.HOME[64],timeout=300))
    q.save(HERE/f"result{i}.json",result)
    q.log("observed",index=i,cache=result["proof"]["cache_tokens"],correct=result["correct"],
          changed=result["introduced"]+result["unresolved"],lost=result["versus_AB"][0]["frozen_lost"])
    return result


def main(act,pin,i):
    need(HERE.name.startswith("tw264-release.") and HERE.parent==host.NEW and i in STAGES,"scope")
    q.checked(HERE,pin)
    q.checked(REF,PIN)
    for f in ("trial211.py","trial212.py"):
        need((REF/f).read_bytes()==(HERE/f).read_bytes(),"base")
    with ExitStack() as stack:
        host.bind(stack,PREV,64)
        if act!="watch":
            need(act in ("check","run","audit"),"action")
            if act!="check":
                need(q.read(CLAIM)==q.read(HERE/"identity.json") and q.read(CLAIM)["launch"]==pin,"claim")
            return child(stack,act,pin,i)
        ready()
        need(i==STAGES[0] and not CLAIM.exists() and not list(r.N.glob("tw264-q64-*")),"unique")
        ident=dict(folder=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
                   launch=pin,stop=host.STOP,formal=False)
        q.save(CLAIM,ident)
        q.save(HERE/"identity.json",ident)
        try:
            completed=[]
            for j in STAGES:
                res=run_stage(pin,j)
                completed.append(j)
                if j!=STAGES[-1]:
                    time.sleep(20)
            q.save(HERE/"terminal.json",dict(formal=False,lossless=False,completed=completed))
        except BaseException as e:
            q.save(HERE/"failure.json",dict(error=str(e)[:240]))
            raise


if __name__=="__main__":
    os.umask(0o077)
    main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
