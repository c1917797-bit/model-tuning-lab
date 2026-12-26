"""Unified release, C1 GSM8K and HumanEval. Retain the original native arm."""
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
from resume195 import q,r,need,s,u,batch,series

PREV="f6b5758e8d1f7819f2dcbbd80ecdde55df389afb50abfc9f013b8e5b10d0b434"
FILL=HERE.parent/"tw200-fill.Sf0MITCl"
CTRL=HERE.parent/"tw208-control.iDtjKxOW"
BASE={32:("tw163-verified.WRhXahof","1fdc435ad1d6147540d157d35bf2075e25b9411f9771040022dfb3b001909a98"),
      64:("tw142-verified-014.R4uyC491","b2a3243e7fdc0c4b9127ffb28f45c3a22a3b716361af1bfe69aecbe8b85f1f60")}
ORDER=[(k,i) for i in [11,12,*range(11)] for k in (32,64)]
BUDGET=2600


def tag(k,i):
    return f"tw209-q{k}-{i:03d}b-"+HERE.name.split(".")[-1].lower()


def setup(stack,k):
    host.bind(stack,PREV,k)
    if k==32:
        import full151 as f
        bundle=f.setup()
        for obj,key,x in [(series.s,"make",f.deploy.make),(series.s,"MEASURE",f.deploy.S26),
                          (series,"SMOKE",f.SMOKE),(series,"SCOPE","Q32-S151-frozen-full")]:
            stack.enter_context(patch.object(obj,key,x))
    else:
        bundle=series.catalog_for(q.D)
    need(bundle[0].ctx.scope==q.R,"native scope")
    return bundle


def native(bundle,k,i):
    t,data=series.selected(bundle,i)
    o,rb,w,f,cat,spec,items,index=data
    need(spec["task"]==("HumanEval" if i>=11 else "GSM8K") and
         all(row["prompt_tokens"]+body["max_tokens"]<=k*1024+512 for row,body,_ in items),"task")
    folder,seal=BASE[k]
    proof=json.loads(q.pin(q.D/folder/"result.json",seal))["inventory"][i]
    ref=proof["A"]
    need(proof["index"]==i and ref["mixed"]==0,"native record")
    first=k==64 and i==0
    p=q.D/"tw141-score.rfc2A5aT/grades" if first else r.HOME[k]/f"part-{i:03d}"
    card="A.json" if first else "A.score.json"
    files=p/"results.sha256"
    q.pin(files,proof["receipt"])
    table=dict((line[66:],line[:64]) for line in files.read_text().splitlines())
    score=json.loads(q.pin(p/card,table[card]))
    owner=q.R/ref["owner"]
    evidence=(q.D/"tw141-gsm.YlcM0f9R" if first else p)/(owner.name+".evidence")
    q.pin(evidence,ref["evidence"])
    q.pin(owner/"SHA256SUMS",ref["inventory"])
    t.q.audit.check_list(owner,evidence,full=True)
    inpath=owner/"native/ENTRY_PLAN.json"
    q.pin(inpath,ref["entry"])
    need(score["owner"]==owner.name and score["entry"]==ref["entry"],"native owner")
    if first:
        import full141
        plan,answers,checks=full141.reopen(t,"A",owner,data[:-1])
    else:
        plan,answers,checks=series.reopen(t,"A",owner,data)
    need(not plan["plugin_env"] and not plan["plugin_hashes"] and plan["arm"]=="A" and
         plan["concurrency"]==1 and plan["spec"]==spec and not plan["profiling"],"baseline")
    post=w.planner.S.S
    need(o.ref(post.__file__)==f["sources"]["postprocess"],"frozen scorer")
    gold=rb.gold_sources(f)
    for (row,ids,txt),check,gr in zip(answers,checks,score["scored"],strict=True):
        need(row["ordinal"]==gr["ordinal"] and check["finish_reason"]==gr["finish"]
             and len(ids)==check["tokens"]==gr["length"] and
             sha256(w.C.canonical(ids)).hexdigest()==gr["ids"],"native token binding")
        if spec["task"]=="HumanEval":
            need(gr["protected"] in ("passed","failed") and
                 gr["correct"]==(gr["protected"]=="passed"),"protected score")
        else:
            need(rb.grade(row,txt,gold,post)["correct"]==gr["correct"],"grade")
    need(sum(a["correct"] for a in score["scored"])==score["correct"],"score")
    return data,plan,answers,score,proof["receipt"]


def entry(t,data,k,root,port,key):
    plan,_=series.entry(t,"A",root.parent/"native",port,data)
    env=dict(t.ctx.env)
    need(not plan["plugin_env"] and not plan["plugin_hashes"] and plan["concurrency"]==1 and
         plan["common_window"]==r.W and env["VLLM_PLUGINS"]==t.h.BASE and
         "q38_weave" not in t.h.BASE and not {"PYTHONPATH","Q38_WEAVE_MODE","Q38_WEAVE_DIR"}.intersection(env)
         and not plan["profiling"] and not plan["formal"] and root.name=="candidate","native")
    add=dict(PYTHONPATH=str(u.SITE),VLLM_PLUGINS=t.h.BASE+",q38_weave",
             Q38_WEAVE_MODE="measure",Q38_WEAVE_DIR=str(root/"q38_weave"))
    env.update(add)
    plan.update(arm="B",stage="S209-serial-quality",plugin_env=add,plugin_hashes=u.installed(),
                wheel=u.WHEEL,code=key,reference=BASE[k][1],full_complete=False)
    return plan,env


def qualify(bundle,k,i,pin):
    info=native(bundle,k,i)
    data,base,_,score,receipt=info
    t=bundle[0]
    with patch.object(t.ctx,"scope",r.N):
        p,_=entry(t,data,k,Path("/plan/candidate"),base["port"],pin)
    fields=("argv","base_env_sha","concurrency","spec","generation","quality","profiling","index")
    need(all(p[x]==base[x] for x in fields) and
         int(p["argv"][p["argv"].index("--max-model-len")+1])==k*1024+512,"deployment drift")
    binding=dict(profile=k,index=i,owner=score["owner"],native=score["entry"],receipt=receipt,
                 plugins=p["plugin_hashes"],wheel=u.WHEEL,task=data[5]["task"],count=data[5]["count"],
                 command=data[2].C.digest(p["argv"]),environment=p["base_env_sha"])
    return info,binding


def collect(data,root,endpoint,link,until,expected):
    # Smoke the first two requests before continuing the very same serial shard.
    w=data[2]
    base=w.wire_case
    seen=[]
    def emit(leaf,task,uid,body,rid,url,timeout):
        rec,wire,size=base(leaf,task,uid,body,rid,url,timeout)
        if len(seen)<2:
            raw,_=data[1].raw_response(w,leaf,rec,wire,rid,body)
            c,=raw["choices"]
            row,ids,txt=expected[len(seen)]
            need(row["id"]==uid and c["token_ids"]==ids and c["text"]==txt,"smoke mismatch")
            seen.append(True)
        return rec,wire,size
    with patch.object(w,"wire_case",emit):
        result=series.collect(data,root,endpoint,link,until)
    need(len(seen)==2,"smoke")
    return result


def audit(t,data,k,info,binding,pin):
    _,_,base,score,_=info
    o,rb,w,f,cat,spec,items,i=data
    owner,=r.N.glob(tag(k,i)+".*")
    need(owner.parent==r.N and owner.resolve(strict=True)==owner,"scope")
    t.q.audit.closed(owner)
    sp.run(["sha256sum","--quiet","-c","candidate.sha256"],cwd=owner,check=True)
    root=owner/"candidate"
    path=root/"ENTRY_PLAN.json"
    e=q.read(path)
    need(e==entry(t,data,k,root,e["port"],pin)[0],"candidate")
    state=q.read(root/"completed.json")
    pid=q.read(root/"pid.json")
    need(state["entry"]==t.f.ref(path) and all(state[p]==v for p,v in pid.items())
         and q.read(root/"cleanup.json")==dict(pid=pid["pid"],server_exit=0),"service")
    proof=s.measure(root,k,e["plugin_hashes"])
    need(proof["mixed_events"]==proof["direct_calls"]==0,"serial path")
    shard=state["shard"]
    answers=[]
    def record(row,ids,text):
        need(0<len(ids)<=2048 and row==items[len(answers)][0],"answers")
        answers.append((row,ids,text))
        return {"correct":None}
    with ExitStack() as stack:
        sources=o.opens(w,cat,stack)
        checks,first=rb.replay_shard(w,dict(cat,alias=f["alias"]),root/f"shard-{i:03d}",
            "full",i,spec,[j[0] for j in items],shard["nonce"],state["entry"],shard["sealed"],sources,record)
    rb.raw_response(w,root/"retirement-barrier",shard["barrier"],shard["barrier_wire"],
                    "qwen38-v030-quality-"+shard["nonce"]+"-retirement-barrier",
                    dict(first,max_tokens=1,ignore_eos=True))
    need(len(answers)==len(checks)==len({x["response_id"] for x in checks})==spec["count"],"missing")
    batch.decode(e,answers)
    exact=0
    for a,b,meta,saved in zip(base,answers,checks,score["scored"],strict=True):
        need(a==b and meta["finish_reason"]==saved["finish"],"different output requires independent review")
        exact+=1
    return dict(binding=binding,owner=owner.name,manifest=t.q.digest(owner/"candidate.sha256"),
        proof=proof,tokens=sum(len(y[1]) for y in answers),exact=exact,correct=score["correct"],
        same_answers_reuse_frozen_verdict=True,formal=False)


def child(stack,act,pin,k,i):
    bundle=setup(stack,k)
    if act=="prepare":
        rows=[qualify(bundle,k,j,pin)[1] for j in range(13)]
        q.save(HERE/f"bindings{k}.json",rows)
        print(k,len(rows),sum(x["count"] for x in rows))
        return
    info,binding=qualify(bundle,k,i,pin)
    need(binding==q.read(HERE/f"bindings{k}.json")[i],"changed binding")
    data=info[0]
    t=bundle[0]
    r.bound(bundle)
    if act=="check":
        print(tag(k,i),int(r.active()))
    elif act=="run":
        for obj,attr,fn in [(u,"entry",entry),(u,"tag",lambda _:tag(k,i)),(u,"BUDGET",BUDGET),
                            (batch,"collect",lambda *a:collect(*a,info[2]))]:
            stack.enter_context(patch.object(obj,attr,fn))
        u.serve(t,data,k,pin)
    else:
        need(act=="audit","action")
        print(json.dumps(audit(t,data,k,info,binding,pin),sort_keys=True,allow_nan=False))

def ready():
    need(r.active()>BUDGET+520 and shutil.disk_usage(HERE).free>12*1024**3,"budget")
    for d in (FILL,CTRL):
        need(not (d/"failure.json").exists(),"preceding failure")


def watch(pin):
    ready()
    need(not list(r.N.glob("tw209-q*")),"duplicate")
    q.log("await_mmlu",until=host.STOP)
    while not all((d/"terminal.json").is_file() for d in (FILL,CTRL)):
        ready()
        time.sleep(20)
    need(q.read(FILL/"terminal.json")["reason"]=="supplement-collected-review-required" and
         q.read(CTRL/"terminal.json")==dict(formal=False,lossless=False),"handoff")
    # Release to MAIN after each cold process, leaving the shared handoff interval.
    next_ok=0
    for k,i in ORDER:
        name=tag(k,i)
        prog=[q.PREFIX,"-B",str(HERE/"serial209.py")]
        q.log("waiting",tag=name,after=next_ok)
        while True:
            ready()
            if time.monotonic()<next_ok or (r.CONTROL/"tp4.json").exists():
                time.sleep(5)
                continue
            need(not list(r.N.glob(name+".*")),"existing owner")
            info=sp.check_output(["npu-smi","info"],text=True,timeout=20)
            if sorted(re.findall(r"No running processes found in NPU ([2345])\s",info))!=list("2345"):
                time.sleep(5)
                continue
            q.checked(HERE,pin)
            cmd=[q.PREFIX,"-B",str(q.ADMIT),"--config",str(r.CFG),"--wait-seconds","60",
                 "tp4",name,"--","timeout","-k","95s",str(BUDGET+170)+"s",
                 *prog,"run",pin,str(k),str(i)]
            q.log("main",tag=name)
            with (HERE/f"run{k}-{i}.log").open("a") as sink:
                result=sp.run(cmd,cwd=r.HOME[k],stdout=sink,stderr=sp.STDOUT)
            owners=list(r.N.glob(name+".*"))
            if result.returncode==75 and not owners:
                time.sleep(8)
                continue
            need(result.returncode==0 and len(owners)==1 and q.read(owners[0]/"exit_code")==0,"terminal")
            next_ok=time.monotonic()+310
            break
        q.log("released",owner=owners[0].name)
        raw=sp.check_output([*prog,"audit",pin,str(k),str(i)],cwd=r.HOME[k],timeout=420)
        rec=json.loads(raw)
        q.save(HERE/f"audit{k}-{i}.json",rec)
        q.log("paired",profile=k,index=i,exact=rec["exact"],correct=rec["correct"])


def main(act,pin,k,i):
    need(HERE.name.startswith("tw209-serial.") and HERE.parent==host.NEW and (k,i) in ORDER,"scope")
    if act!="prepare":
        q.checked(HERE,pin)
    with ExitStack() as stack:
        if act!="watch":
            return child(stack,act,pin,k,i)
        host.bind(stack,PREV,k)
        q.checked(FILL,"d9228ac7b74c054b14828ada4890336bf2fc881be8951ff89000fe3dcf776b6e")
        q.checked(CTRL,"0649f089cc6b9fe9bd0407a73ebab1ac73cce39cd670cc2c4fe9da8ac686acd8")
        ident=dict(folder=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
                   launch=pin,stop=host.STOP,formal=False)
        q.save(host.NEW/"tw209-claim.json",ident)
        q.save(HERE/"identity.json",ident)
        try:
            watch(pin)
            q.save(HERE/"terminal.json",dict(formal=False,reason="serial-collected-review-required"))
        except BaseException as e:
            q.save(HERE/"failure.json",dict(error=str(e)[:240]))
            raise


if __name__=="__main__":
    os.umask(0o077)
    main(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
