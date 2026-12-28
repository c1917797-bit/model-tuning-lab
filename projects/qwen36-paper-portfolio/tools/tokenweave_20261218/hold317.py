"""S317. Unmodified 64K workload, original native and historical plugin agreed on all 384."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import trial306 as cold
from trial306 import host,q,r,need,HERE,PREV,parent,rc,prev
import build316 as builder,receipt316 as receipt306

K=HERE.parent/"tw316-wheel.CSYOQRYd"
KP="c4daa16a1bc47349aa4c7b671ba7e705ec114477fc8dd01f2dd825eef028030d"
WHEEL="85bcfa975168cb8b04dc86e623ba6b623ebff666eb4abefd179d68069c244df7"
from clean297 import prior,batch,s,u,geometry,ready



I=71
KIND=64
PREVIOUS=HERE.parent/"tw316-cold.mVkyZFTv"
OLD="80302e38252492342a53ade4e6b65691687cc519023d7cc40133653ac4927e30"
CLAIM=HERE.parent/"tw317-claim.json"
PROG=[q.PREFIX,"-B",str(HERE/"hold317.py")]
HISTORY=prior.prior.REVIEW


def name(*args):
    return "tw317-q64-071-"+HERE.name.split(".")[-1].lower()


def prior_recheck(k):
    q.pin(HISTORY,prior.prior.REVIEW_SHA)
    data=q.read(HISTORY)["profiles"][str(k)]
    pin=data["receipts"][data["indices"].index(I)]
    part=host.JOB/str(k)/f"part-{I:03d}"
    q.pin(part/"results.sha256",pin)
    script=("from review200 import p; import sys; from pathlib import Path; "
            "rec=p.audit(Path(sys.argv[1]),64,71,sys.argv[2]); "
            "assert rec['receipt']==sys.argv[2] and not rec['frozen_lost']")
    parent.sp.run([q.PREFIX,"-B","-c",script,str(host.JOB),pin],check=True,cwd=prior.prior.TOOLS,timeout=140)
    native,old=[q.read(part/(a+".score.json"))["scored"] for a in "AB"]
    need(len(native)==384 and len(old)==384 and
         all((a["ordinal"],a["ids"],a["text"],a["finish"],a["correct"])==
             (b["ordinal"],b["ids"],b["text"],b["finish"],b["correct"])
             for a,b in zip(native,old,strict=True)),"negative control")
    return part,pin


def entry(t,data,k,root,port,key):
    plan,env=rc.entry(t,data,k,root,port,key)
    need(k==64 and data[-1]==I and env["VLLM_PLUGINS"]==t.h.BASE+",q38_weave"
         and env["PYTHONPATH"]==str(K/"site") and "Q311_TRACE" not in env,"unassisted")
    plan.update(stage="S317-free-negative-control",family="q38_weave-"+builder.VERSION,
                reference=prior.prior.ORDER[k,I])
    return plan,env


def report(t,data,pin,part,source):
    owner,=r.N.glob(name()+".*")
    root=owner/"candidate"
    score=s.audit173.audit(t,data,KIND,owner,pin)
    proof=score["proof"]
    need(proof["resident"]==692 and proof["cache_tokens"]==735281 and not (root/"pressure.json").exists(),
         "64K independent wheel")
    frames=geometry(root)
    need(len(frames)==12 and len(score["scored"])==384,"sample")
    matches=[]
    for arm,role in (("A","native"),("B","candidate")):
        ref=q.read(part/(arm+".score.json"))
        other=host.OLD/ref["owner"]/role
        prev_frames=geometry(other)
        pairs=[]
        packets=[]
        for path in sorted(root.glob("batch-*")):
            old=other/path.name
            need((old/"REQUEST.json").read_bytes()==(path/"REQUEST.json").read_bytes(),"request")
            a=list(zip(parent.stream(old),parent.stream(path),strict=True))
            pairs.extend(a)
            packets.append(sum(x==y for x,y in a))
        zipped=list(zip(ref["scored"],score["scored"],strict=True))
        need(len(pairs)==384 and all(u["ordinal"]==v["ordinal"] for u,v in zipped),"slots")
        diff=[u["ordinal"] for u,v in zipped if u["ids"]!=v["ids"]]
        need(len(diff)==sum(x[0]!=y[0] for x,y in pairs),"binding")
        matches.append(dict(arm=arm,exact=384-len(diff),same=sum(packets),packets=packets,
             geometry=frames==prev_frames,different=diff,
             frozen_lost=[u["ordinal"] for u,v in zipped if u["correct"] and not v["correct"]],
             frozen_gain=[u["ordinal"] for u,v in zipped if not u["correct"] and v["correct"]],
             last_lost=[u["ordinal"] for u,v in zipped if u["last"] and not v["last"]]))
    good=[q.read(part/(a+".score.json"))["correct"] for a in "AB"]+[score["correct"]]
    result=dict(owner=owner.name,reference=source,profile=64,index=I,launch=pin,
                manifest=t.q.digest(owner/"candidate.sha256"),proof=proof,tokens=score["tokens"],
                wheel=WHEEL,prefill=[[p[0] for p in x["prefill"]] for x in frames],count=384,
                recovered=0,introduced=len(matches[0]["different"]),unresolved=0,correct=good,
                versus_AB=matches,decision=dict(witness=all(x["same"]==384 and x["geometry"] and
                not x["frozen_lost"] for x in matches) and len(set(good))==1,accepted=False),
                free=True,formal=False,lossless=False)
    print(json.dumps(result,sort_keys=True,allow_nan=False))


def child(stack,act,pin):
    k=KIND
    part,source=prior_recheck(k)
    prior.prior.ORDER[k,I]=source
    t,data=batch.setup(stack,k,I)
    plan=batch.preview(t,data)
    release,_=prior.OLD(t,data,k,Path("/plan/candidate"),1,host.KEY)
    plan.update(plugins=release["plugin_hashes"],wheel=u.WHEEL,release=host.KEY,mode="measure")
    frozen=q.read(part/"plan.json")
    need(frozen["window"]==q.read(host.NEW/"window.json")["previous_window"],"prior window")
    need(plan==dict(frozen,window=host.W) and len(list(batch.groups(data)))==12,"deployment")
    for obj,attr,fn in [(u,"SITE",K/"site"),(u,"WHEEL",WHEEL),(u,"installed",parent.installed),
                        (u,"entry",entry),(u,"tag",name),(u,"BUDGET",batch.TIMEOUT),
                        (s.audit173.ranks173,"workers",cold.workers)]:
        stack.enter_context(patch.object(obj,attr,fn))
    new,_=entry(t,data,k,Path("/plan/candidate"),1,pin)
    need(plan["argv"]==data[2].C.digest(new["argv"]) and plan["environment"]==new["base_env_sha"]
         and plan["generation"]==new["generation"] and new["common_window"]==host.W
         and new["plugin_hashes"]!=plan["plugins"] and new["wheel"]!=plan["wheel"],"comparison")
    if act=="check":
        print(name(),source,int(r.active()),WHEEL)
    elif act=="run":
        u.serve(t,data,k,pin)
    else:
        need(act=="audit","action")
        report(t,data,pin,part,source)


def fixed(pin):
    need(HERE.name.startswith("tw317-held.") and HERE.parent==host.NEW,"scope")
    for folder,p in ((HERE,pin),(K,KP),(PREVIOUS,OLD)):
        q.checked(folder,p)
    for f in (HERE.parent/"tw306-trial.iuwe86JO").glob("*.py"):
        need(f.read_bytes()==(PREVIOUS/f.name).read_bytes()==(HERE/f.name).read_bytes(),"base")
    need(not (HERE/"only").exists(),"no diagnostic plugin")
    for item in ("build316.py","idle315.py","receipt316.py"):
        need((HERE/item).read_bytes()==(PREVIOUS/item).read_bytes(),"candidate files")


def gate():
    terminal=q.read(PREVIOUS/"terminal.json")
    need(not (PREVIOUS/"failure.json").exists() and terminal["decision"]["witness"],"controlled check")
    data=parent.sp.check_output([q.PREFIX,"-B",str(PREVIOUS/"check316.py"),"audit",OLD,"rc4"],
                                cwd=r.HOME[32],timeout=300)
    need(data==(PREVIOUS/"rc4.json").read_bytes(),"upstream audit")
    rec=json.loads(data)
    need(rec["decision"]==terminal["decision"] and rec["pressure"]["activated"] and
         rec["decision"]["pair_observed"] and rec["decision"]["same"]==384 and
         rec["decision"]["geometry"] and rec["wheel"]==WHEEL,"outcome")


def main(act,pin,k):
    fixed(pin)
    need(k==KIND and act in ("check","watch","run","audit"),"arguments")
    with ExitStack() as stack:
        host.bind(stack,PREV,k)
        stack.enter_context(builder.configure(K))
        for obj,attr,fn in [(parent,"K",K),(parent,"KP",KP),(parent,"WHEEL",WHEEL),(parent,"PROG",PROG),
                            (parent,"receipt297",receipt306),(parent,"name",name),
                            (prior,"receipt264",receipt306),(rc,"receipt302",receipt306)]:
            stack.enter_context(patch.object(obj,attr,fn))
        if act!="watch":
            if act!="check":
                need(q.read(CLAIM)==q.read(HERE/"identity.json") and q.read(CLAIM)["launch"]==pin,"claim")
                need(q.read(PREVIOUS/"terminal.json")["decision"]["witness"],"upstream")
            return child(stack,act,pin)
        ready()
        need(not CLAIM.exists() and not list(r.N.glob("tw317-q*")),"unique")
        ident=dict(folder=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text(
            ).rsplit(")",1)[1].split()[19]),launch=pin,stop=host.STOP,formal=False)
        q.save(CLAIM,ident)
        q.save(HERE/"identity.json",ident)
        try:
            q.log("await_S316",until=host.STOP)
            while not (PREVIOUS/"terminal.json").is_file():
                ready()
                need(not (PREVIOUS/"failure.json").exists(),"S316 failed")
                time.sleep(10)
            gate()
            q.log("gate_passed")
            result=parent.run_stage(pin,k)
            q.save(HERE/"terminal.json",dict(formal=False,lossless=False,decision=result["decision"]))
        except BaseException as e:
            q.save(HERE/"failure.json",dict(error=str(e)[:240]))
            raise


if __name__=="__main__":
    os.umask(0o077)
    main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
