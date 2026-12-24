"""Separate full MMLU protocol. Native list-of-token-prompts, BS32, normal EOS.

Run one fresh process from the frozen per-profile home. No generated code is
executed. Everything that contains questions, answers or token IDs stays on yyp.
"""
from contextlib import ExitStack
from hashlib import sha256
import http.client
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time
from urllib.parse import urlsplit
import uuid
from unittest.mock import patch

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent))
import renew164 as r
from renew164 import q,pin,need
import serial142 as series
from smoke57 import ROLES

CODE="b68cf49939a203cf0f90c377cb241ba7402f17e578cedc6824d6ca3748c1f01c"
WIDTH=32
CAP=16*1024**2
RULE="a3c40c6cbccaf908d093f63cc44843452e1eed44777c47df534325160de4de79"
SCOPE="MMLU-v030-batched-prompts-32"
TIMEOUT=1800


def ranges():
    # Keep the pilot as a complete paired checkpoint and predeclare all other boundaries.
    return [(13,14)]+[(i,min(i+3,123)) for i in range(14,123,3)]


def tag(k,i,a):
    need(k in (32,64) and i in dict(ranges()) and a in ROLES,"task")
    return f"tw170-q{k}-{i:03d}"+a.lower()


def guard(key):
    need(BASE.parent==r.N and BASE.name.startswith("tw170-batch."),"job tree")
    q.checked(BASE,key)
    q.checked(r.N,CODE)


def body_for(group):
    need(0<len(group)<=WIDTH,"size")
    expect=dict(model="qwen38-27b",max_tokens=2048,ignore_eos=False,
                temperature=0,top_p=1,seed=0,n=1,stream=False,return_token_ids=True)
    prompts=[]
    for row,body,_ in group:
        need(row["task"]=="MMLU" and body==dict(expect,prompt=body["prompt"]) and
             len(body["prompt"])==row["prompt_tokens"] and all(type(x) is int and x>=0
             for x in body["prompt"]),"request drift")
        prompts.append(body["prompt"])
    return dict(expect,prompt=prompts)


def parse(body,doc):
    prompts=body["prompt"]
    need(isinstance(doc.get("id"),str) and doc["id"] and not doc.get("error")
         and doc["model"]==body["model"] and len(doc["choices"])==len(prompts),"response")
    out=[]
    for i,(prompt,c) in enumerate(zip(prompts,doc["choices"],strict=True)):
        ids=c["token_ids"]
        need(type(c["index"]) is int and c["index"]==i and c["prompt_token_ids"]==prompt
             and c["finish_reason"] in ("stop","length") and isinstance(c["text"],str)
             and 0<len(ids)<=body["max_tokens"] and all(type(x) is int and x>=0 for x in ids)
             and (c["finish_reason"]!="length" or len(ids)==body["max_tokens"]),"choice")
        out.append((ids,c["text"],c["finish_reason"]))
    use=doc["usage"]
    n=sum(map(len,prompts))
    m=sum(len(x[0]) for x in out)
    need([use[k] for k in ("prompt_tokens","completion_tokens","total_tokens")]==[n,m,n+m],"usage")
    return out


def send(path,endpoint,body,until,rid):
    url=urlsplit(endpoint)
    need(url.scheme=="http" and url.hostname=="127.0.0.1" and url.path=="/v1/completions"
         and url.port and time.monotonic()<until,"endpoint")
    path.mkdir(mode=0o700)
    q.save(path/"REQUEST.json",body)
    raw=(path/"REQUEST.json").read_bytes()
    h=http.client.HTTPConnection(url.hostname,url.port,timeout=min(360,until-time.monotonic()))
    start=time.monotonic_ns()
    try:
        h.request("POST",url.path,raw,{"Content-Type":"application/json","X-Request-Id":rid})
        resp=h.getresponse()
        data=resp.read(CAP+1)
        end=time.monotonic_ns()
        with (path/"RESPONSE.json").open("xb") as f:
            f.write(data)
        meta=dict(status=resp.status,rid=rid,begin=start,end=end,bytes=len(data),
                  request=sha256(raw).hexdigest(),response=sha256(data).hexdigest())
        q.save(path/"HTTP.json",meta)
        need(resp.status==200 and 0<len(data)<=CAP and time.monotonic()<until,"HTTP failure")
        rows=parse(body,json.loads(data))
        return dict(meta=meta,tokens=sum(len(x[0]) for x in rows))
    finally:
        h.close()


def read_http(path,body,rid):
    m=q.read(path/"HTTP.json")
    need(m["status"]==200 and m["rid"]==rid and 0<m["begin"]<m["end"] and
         0<m["bytes"]<=CAP and json.loads(pin(path/"REQUEST.json",m["request"]))==body,"wire")
    data=pin(path/"RESPONSE.json",m["response"])
    need(len(data)==m["bytes"],"bytes")
    doc=json.loads(data)
    rows=parse(body,doc)
    return dict(meta=m,tokens=sum(len(x[0]) for x in rows)),doc["id"],rows


def groups(data):
    items=data[6]
    for j in range(0,len(items),WIDTH):
        group=items[j:j+WIDTH]
        yield f"batch-{group[0][0]['ordinal']:05d}",group,body_for(group)


def barrier(data):
    # One retiring request outside the score and denominator.
    return dict(body_for(data[6][:1]),max_tokens=1,ignore_eos=True)


def collect(data,root,endpoint,link,until):
    nonce=uuid.uuid4().hex
    packets=[]
    total=0
    for name,group,body in groups(data):
        packet=send(root/name,endpoint,body,until,f"tw170-{nonce}-{name}")
        packets.append(packet)
        total+=len(group)
        print("completed",total,"tokens",packet["tokens"],flush=True)
    last=send(root/"retirement-barrier",endpoint,barrier(data),until,f"tw170-{nonce}-end")
    return dict(nonce=nonce,packets=packets,retired=last)


def setup(stack,k,i):
    records=r.check(CODE,k)
    stop=dict(ranges())[i]
    if k==32:
        import full151 as f
        bundle=f.setup()
        stack.enter_context(patch.object(series.s,"make",f.deploy.make))
        stack.enter_context(patch.object(series.s,"MEASURE",f.deploy.S26))
        stack.enter_context(patch.object(series,"SMOKE",f.SMOKE))
        stack.enter_context(patch.object(bundle[0].ctx.mp,"stage",lambda *a:f.deploy.stage(bundle[0],*a)))
    else:
        bundle=series.catalog_for(q.D)
    specs=[]
    items=[]
    for j in range(i,stop):
        t,data=series.selected(bundle,j)
        plan=f.plan(t,data) if k==32 else series.plan(t,data)
        need(records[j]["index"]==j and records[j]["plan"]==plan and
             data[5]["task"]=="MMLU","frozen batch")
        specs.append(data[5])
        items.extend(data[6])
    start=1483+128*(i-13)
    need([y[0]["ordinal"] for y in items]==list(range(start,min(15525,start+128*(stop-i)))),"order")
    spec=dict(task="MMLU",first_ordinal=start,count=len(items),parts=specs)
    data=(*data[:5],spec,items,i)
    r.bound(bundle)
    stack.enter_context(patch.object(series,"SCOPE",SCOPE))
    native=series.entry
    def entry(*a):
        p,files=native(*a)
        p.update(concurrency=WIDTH,request_format="list-of-token-prompts",deployment=k,
                 catalog=r.CAT[k],batch_protocol=key_digest())
        need(p["common_window"]==r.W and p["profiling"] is False,"window")
        return p,files
    stack.enter_context(patch.object(series,"entry",entry))
    return t,data


def key_digest():
    return sha256((BASE/"launch.sha256").read_bytes()).hexdigest()


def preview(t,data):
    a,b=[series.entry(t,arm,Path("/plan")/ROLES[arm],1,data)[0] for arm in "AB"]
    need(a["argv"]==b["argv"] and a["base_env_sha"]==b["base_env_sha"] and
         not a["plugin_env"] and not a["plugin_hashes"] and b["plugin_hashes"]==t.old["plugin_hashes"],
         "deployment drift")
    bodies=[data[2].C.digest(x) for _,_,x in groups(data)]
    return dict(spec=data[5],index=data[-1],concurrency=WIDTH,window=r.W,
                code=key_digest(),smoke=series.SMOKE,packets=bodies,plugins=b["plugin_hashes"],
                generation=a["generation"],environment=a["base_env_sha"],argv=data[2].C.digest(a["argv"]))


def decode(plan,answers):
    env=dict(os.environ,ASCEND_RT_VISIBLE_DEVICES="",TORCH_DEVICE_BACKEND_AUTOLOAD="0",
             HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    need(0<len(answers)<=384,"stage size")
    for start in range(0,len(answers),128):
        chunk=answers[start:start+128]
        out=sp.check_output([plan["argv"][0],"-B",q.grade.__file__,"decode",str(q.D)],
            input=json.dumps([y[1] for y in chunk]),text=True,timeout=140,env=env)
        need(json.loads(out.strip().splitlines()[-1])==[a[2] for a in chunk],"decoder")


def audit(t,data,k,a,owner):
    o,rb,w,f,cat,spec,items,i=data
    need(owner.resolve(strict=True)==owner and owner.parent==r.N and
         owner.name.startswith(tag(k,i,a)+"."),"owner")
    t.q.audit.closed(owner)
    root=owner/ROLES[a]
    need(root.resolve(strict=True)==root and not (owner/ROLES["B" if a=="A" else "A"]).exists(),"arm")
    ep=root/"ENTRY_PLAN.json"
    plan=q.read(ep)
    expected,files=series.entry(t,a,root,plan["port"],data)
    need(plan==expected and plan["concurrency"]==WIDTH,"entry")
    state=q.read(root/"completed.json")
    pid=q.read(root/"pid.json")
    need(state["entry"]==t.f.ref(ep) and all(state[p]==v for p,v in pid.items())
         and q.read(root/"cleanup.json")==dict(pid=pid["pid"],server_exit=0),"service")
    proof={}
    if a=="B":
        t.q.check_site(root,files)
        sys.path.append(str(r.HOME[32]))
        import smoke150 as dep
        proof=dep.check_workers(t,root)
        if k==64:
            xx=json.loads(sp.check_output([sys.executable,"-B",q.grade.__file__,"workers",str(q.D),str(owner)],
                          text=True,timeout=120))
            need(xx["resident"]==692 and xx["pids"]==proof["pids"] and all(xx["visible_in_log"]),"resident")
            proof["resident"]=xx["resident"]
    else:
        need(not any((root/name).exists() for name in ("site","q38_resident38","q38_weave")),"native")
    done=state["shard"]
    nonce=done["nonce"]
    seen=set()
    answers=[]
    last=0
    for (name,group,body),want in zip(groups(data),done["packets"],strict=True):
        packet,uid,rows=read_http(root/name,body,f"tw170-{nonce}-{name}")
        need(packet==want and uid not in seen and packet["meta"]["begin"]>last,"order or repeated HTTP")
        last=packet["meta"]["end"]
        seen.add(uid)
        for (row,_,_),values in zip(group,rows,strict=True):
            answers.append((row,*values))
    ret,uid,_=read_http(root/"retirement-barrier",barrier(data),f"tw170-{nonce}-end")
    need(ret==done["retired"] and uid not in seen and ret["meta"]["begin"]>last,"retirement")
    need(len(answers)==spec["count"],"missing")
    decode(plan,answers)
    import mmlu159 as m
    pin(Path(m.__file__),RULE)
    gold=rb.gold_sources(f)
    post=w.planner.S.S
    need(o.ref(post.__file__)==f["sources"]["postprocess"],"frozen postprocess")
    scored=[]
    for row,ids,txt,why in answers:
        g=rb.grade(row,txt,gold,post)
        z=m.strict_line(txt) if why=="stop" else None
        scored.append(dict(ordinal=row["ordinal"],finish=why,length=len(ids),
            ids=sha256(w.C.canonical(ids)).hexdigest(),text=sha256(txt.encode()).hexdigest(),
            correct=g["correct"],missing=g["prediction"] is None,
            last=(z==g["gold"] if z is not None else None)))
    return dict(profile=k,arm=a,index=i,owner=owner.name,entry=t.q.digest(ep),spec=spec,
        packets=len(seen),proof=proof,scored=scored,tokens=sum(x["length"] for x in scored),
        correct=sum(x["correct"] for x in scored),formal=False,concurrency=WIDTH)


def execute(key,k,i,a,action):
    guard(key)
    name=tag(k,i,a)
    with ExitStack() as stack:
        t,data=setup(stack,k,i)
        plan=preview(t,data)
        if action=="check":
            print(json.dumps(plan,sort_keys=True,allow_nan=False))
            return
        dest=BASE/str(k)/f"part-{i:03d}"
        need(plan==q.read(dest/"plan.json"),"plan drift")
        if action=="run":
            owner=t.h.owner_dir()
            need(owner.parent==r.N and owner.name.startswith(name+".") and r.active()>TIMEOUT+125,"MAIN")
            with patch.object(series,"collect",collect),patch.object(series,"seconds",lambda _:TIMEOUT):
                series.run(t,a,data)
            return
        need(action in ("score","recheck"),"action")
        owner,=r.N.glob(name+".*")
        output=audit(t,data,k,a,owner)
        score=dest/(a+".score.json")
        if action=="recheck":
            need(output==q.read(score),"replay")
        else:
            q.save(score,output)
        q.log("scored",owner=owner.name,tokens=output["tokens"],correct=output["correct"])


if __name__=="__main__":
    os.umask(0o077)
    act,key,k,i,a=sys.argv[1:]
    execute(key,int(k),int(i),a,act)
