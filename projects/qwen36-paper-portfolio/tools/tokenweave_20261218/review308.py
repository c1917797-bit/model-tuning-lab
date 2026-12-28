"""Read the seven original regression shards, pinned to one user wheel only."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess as sp
import sys


WHEEL="a6c125d79d6c70c00146b397b1937af72e9687a80bec8bd614dc503579e62c7b"
CASES={(32,116):14719,(64,116):14735,(32,17):2122,(64,17):2122,
       (32,122):15468,(32,14):1731,(32,71):9134}
JOBS={
    302:("tw302-clean.TfAZ8qtP","clean302.py","dfa5a54aa7e3e852e3b59bb5881ad165a7ad76d418a2f9a1e9f62c6d15a05367"),
    304:("tw304-resume.KF161h3v","resume304.py","800e1d32d19b8fd36eac8e0e470d772ab85ad0cdeecdde8c816500d2415adf4c"),
    307:("tw307-remaining.Kkn8k53Y","remaining307.py","b4df7daf14293ac93c9a9d5eddcf17cae10088e272cc6c532cc5256a3cf6a4f5")}
PIN303="bfaa3eb3849710518f462fddddc6b0427e93d9c827c1903c46f94095a6e2776f"


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def check_record(rec,k,i):
    target=CASES[k,i]
    n=90 if i==122 else 384
    need(rec["profile"]==k and rec["index"]==i and rec["wheel"]==WHEEL and
         rec["formal"] is False and rec["lossless"] is False,"protocol")
    a,b=rec["versus_AB"]
    need([a["arm"],b["arm"]]==["A","B"] and len(set(rec["proof"]["pids"]))==4,"binding")
    for x in (a,b):
        need(n==x["exact"]+len(set(x["different"])) and len(set(x["different"]))==len(x["different"]) and
             set(x["frozen_lost"]+x["frozen_gain"]).issubset(x["different"]),"request-level counts")
    good=rec["correct"]
    need(len(good)==3 and good[2]-good[0]==len(a["frozen_gain"])-len(a["frozen_lost"]),"grading")
    old_changes=rec["recovered"]+rec["unresolved"]
    need(rec["introduced"]+rec["unresolved"]==len(a["different"]) and
         rec["targets_exact"]==([] if target in a["different"] else [target]),"case")
    decision=rec["decision"]
    need(0<=decision["same"]<=a["exact"]<=n and decision["accepted"] is False,"HTTP result")
    return dict(profile=k,index=i,owner=rec["owner"],manifest=rec["manifest"],count=n,
                original=n-old_changes,ids=a["exact"],same=decision["same"],tokens=rec["tokens"],
                native=good[0],old=good[1],candidate=good[2],lost=a["frozen_lost"],gained=a["frozen_gain"],
                last_lost=a["last_lost"],changed=a["different"],recovered=rec["recovered"],
                new=rec["introduced"],remaining=rec["unresolved"],target=target,
                target_exact=target in rec["targets_exact"],target_retained=target not in a["frozen_lost"],
                geometry=decision["geometry"],subblock=rec["proof"]["subblock_active"],
                intake=rec["proof"]["activated"],direct=rec["proof"]["direct_calls"])


def totals(rows):
    need([(r["profile"],r["index"]) for r in rows]==list(CASES)[:len(rows)] and
         len(rows)==len(set(r["owner"] for r in rows)) and 0<len(rows)<=7, "distinct ordered services")
    overall={}
    for k in (32,64):
        group=[r for r in rows if r["profile"]==k]
        info={key:sum(r[key] for r in group) for key in ("count","same","ids","tokens","original",
              "native","old","candidate","recovered","remaining","new","target_exact","target_retained")}
        info.update(shards=len(group), lost=[x for r in group for x in r["lost"]],
                    gained=[x for r in group for x in r["gained"]])
        need(info["count"]-info["ids"]==info["new"]+info["remaining"] and
             info["ids"]-info["original"]==info["recovered"]-info["new"],"totals")
        overall[str(k)]=info
    return overall


def audit(l,w,y,count):
    need(count in range(1,8),"count")
    rows=[]
    for k,i in list(CASES)[:count]:
        job=302 if i==116 else 304 if i==17 else 307
        folder,file,pin=JOBS[job]
        d=l/folder
        arg=k if job!=307 else i
        sub=d/("result%d.json"%arg)
        need(digest(d/"launch.sha256")==pin and read(l/("tw%d-claim.json"%job))==read(d/"identity.json")
             and read(d/"identity.json")["launch"]==pin,"launch")
        sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=d,check=True)
        data=sp.check_output([sys.executable,"-B",str(d/file),"audit",pin,str(arg)],
                             cwd=w if k==32 else y,timeout=420)
        rec=json.loads(data)
        need(data==sub.read_bytes() and rec["launch"]==(PIN303 if (k,i)==(32,17) else pin),"reproduction")
        row=check_record(rec,k,i)
        row["audit"]=digest(sub)
        rows.append(row)
    return dict(complete_regression_cohort=count==7,wheel=WHEEL,profiles=totals(rows),services=rows,
                formal=False,lossless=False,full_mmlu=False,accepted=False)


if __name__=="__main__":
    print(json.dumps(audit(*map(Path,sys.argv[1:4]),int(sys.argv[4])),sort_keys=True,allow_nan=False))
