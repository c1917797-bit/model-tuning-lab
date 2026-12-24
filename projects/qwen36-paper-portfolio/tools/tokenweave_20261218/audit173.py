"""Reopen the sealed unified diagnostic and score the same requests, never timing."""
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import json
import subprocess as sp
import sys
import ranks173

def audit(t,data,k,owner,key):
    from unified173 import entry,tag,installed,WHEEL
    from batch170 import r,q,need,pin,read_http,groups,barrier,decode,RULE,WIDTH
    o,rb,w,f,cat,spec,items,i=data
    need(owner.resolve(strict=True)==owner and owner.parent==r.N and
         owner.name.startswith(tag(k)+".") and not (owner/"native").exists(),"owner")
    t.q.audit.closed(owner)
    sp.run(["sha256sum","--quiet","-c","candidate.sha256"],cwd=owner,check=True)
    root=owner/"candidate"
    ep=root/"ENTRY_PLAN.json"
    plan=q.read(ep)
    expected,_=entry(t,data,k,root,plan["port"],key)
    need(plan==expected and installed()==plan["plugin_hashes"] and plan["wheel"]==WHEEL,"entry")
    state=q.read(root/"completed.json")
    pid=q.read(root/"pid.json")
    need(state["entry"]==t.f.ref(ep) and all(state[p]==v for p,v in pid.items())
         and q.read(root/"cleanup.json")==dict(pid=pid["pid"],server_exit=0),"service")
    proof=ranks173.workers(root,k,plan["plugin_hashes"])
    a="B"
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



def report(u,key,k):
    sys.path.insert(0,str(u))
    import unified173 as run
    from unified173 import q,r,need,batch
    import queue170
    need(u==run.HERE and run.__file__==str(u/"unified173.py"),"launcher")
    with ExitStack() as stack:
        t,data=run.setup(stack,key,k)
        owner,=r.N.glob(run.tag(k)+".*")
        score=audit(t,data,k,owner,key)
        path=run.pilot(k)
        a=q.read(path/"A.score.json")
        old=q.read(path/"B.score.json")
        need(queue170.compare(a,old)==q.read(path/"compare.json"),"old pilot")
        comp=queue170.compare(a,score)
        delta=[x["ordinal"] for x,y in zip(old["scored"],score["scored"],strict=True)
               if x["ids"]!=y["ids"]]
        return dict(owner=owner.name,launch=key,reference=run.RESULT[k],wheel=run.WHEEL,
                    proof=score["proof"],versus_native=comp,changed_ids_vs_old=delta,
                    candidate=t.q.digest(owner/"candidate.sha256"),manifest=t.q.digest(owner/"SHA256SUMS"),
                    entry=score["entry"],finished=(owner/"ended_target_clock").read_text().strip(),
                    diagnostic_only=True,formal=False,lossless=False)


if __name__=="__main__":
    u,key,k=sys.argv[1:]
    print(json.dumps(report(Path(u),key,int(k)),sort_keys=True,allow_nan=False))
