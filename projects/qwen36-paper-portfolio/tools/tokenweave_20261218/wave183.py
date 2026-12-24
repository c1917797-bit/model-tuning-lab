"""Audit sequential MMLU packets when one packet begins with consecutive prefill-only steps."""
from pathlib import Path
import json
import sys
from q64_audit import check,read,closed,digest
from risk138 import PAT


def partition(rows,volumes,barrier):
    # Each HTTP packet finishes before the next one is submitted. The aggregate
    # context volume is known even if a prompt is chunked or finishes early.
    groups=[]
    pending=0
    check(volumes and min(volumes)>0 and barrier>0,"volumes")
    for j,(step,n,c,d,g) in enumerate(rows):
        check(j==step and 1<=n+d<=32 and bool(n)==bool(c) and d<=g<=2*d,"geometry")
        if n and not pending:
            check(not d and len(groups)<=len(volumes),"ambiguous next packet")
            pending=(volumes+[barrier])[len(groups)]
            groups.append([])
        check(groups and c<=pending,"missing start or crossed boundary")
        pending-=c
        groups[-1].append((n,c,d,g))
    check(not pending and len(groups)==len(volumes)+1 and groups[-1]==[(1,barrier,0,0)],
          "retirement barrier")
    return groups[:-1]


def compatible(rows,packets,barrier):
    # This is a compatibility check, not an observation of APC. Require an
    # earlier exact token prefix and a unique partition. Never change HTTP usage.
    from itertools import product
    from math import prod
    seen=set()
    candidates=[]
    for prompts in packets:
        total=sum(map(len,prompts))
        reuse=sum(len(p)>896 and tuple(p[:896]) in seen for p in prompts)
        candidates.append([total-896*i for i in range(reuse+1)])
        seen.update(tuple(p[:896]) for p in prompts if len(p)>896)
    check(prod(map(len,candidates))<=4096,"ambiguous search")
    valid=[]
    for volumes in product(*candidates):
        try:
            groups=partition(rows,list(volumes),barrier)
        except ValueError:
            continue
        valid.append((groups,[v[0]-x for v,x in zip(candidates,volumes,strict=True)]))
    check(len(valid)==1,"no unique packet alignment")
    return valid[0]


def geometry(root,proof):
    def volume(path):
        body=read(path/"REQUEST.json")
        use=read(path/"RESPONSE.json")["usage"]
        check(use["prompt_tokens"]==sum(map(len,body["prompt"])) and
              use["prompt_tokens_details"]["cached_tokens"]==0,"cached or changed input")
        return body["prompt"]
    folders=sorted(root.glob("batch-*"))
    check(len(folders)==proof["packets"],"batch count")
    log=(root/"server.stdout").read_text(errors="replace")
    rows=[tuple(map(int,x)) for x in PAT.findall(log)]
    check(len(rows)==log.count("Iteration("),"iteration count")
    groups,gaps=compatible(rows,[volume(f) for f in folders],sum(map(len,volume(root/"retirement-barrier"))))
    out=[]
    mixed=[]
    for path,steps,gap in zip(folders,groups,gaps,strict=True):
        body=read(path/"REQUEST.json")
        item=dict(request=digest(path/"REQUEST.json"),first=int(path.name.split("-")[-1]),
                  n=len(body["prompt"]),gap=gap,prefill=[x for x in steps if x[0]],steps=len(steps),direct=0)
        mixed.extend((item,n+d,c+g) for n,c,d,g in steps if n and d)
        out.append(item)
    if proof["arm"]=="B":
        for rank in range(4):
            path=root/"q38_weave"/"vtc22"/f"vtc22-{rank}.jsonl"
            events=list(map(json.loads,path.read_bytes().splitlines()))[2:]
            for (p,n,sz),e in zip(mixed,events,strict=True):
                check(e["rank"]==rank and not e["failed"] and e["event"]=="mixed" and
                      e["requests"]==n and e["scheduled"]==sz,"mixed alignment")
                p["direct"]+=len(e["hits"])
        check(sum(x["direct"] for x in out)==proof["proof"]["direct_calls"],"direct")
    return out


def load(job,folder,k,arm,index):
    source=folder/f"{k}{arm}.json"
    audit=read(source)
    entry=job/str(k)/f"part-{index:03d}"/(arm+".score.json")
    check(digest(entry)==audit["score"],"score")
    score=read(entry)
    owner=job.parent/score["owner"]
    check(owner.parent==job.parent and owner.resolve(strict=True)==owner
          and score["profile"]==k and score["arm"]==arm and score["index"]==index
          and score["owner"]==audit["owner"] and score["wheel"]==audit["wheel"]
          and (score["wheel"] is None)==(arm=="A"),"wrong arm")
    closed(owner)
    groups=geometry(owner/("native" if arm=="A" else "candidate"),score)
    return dict(audit=digest(source),score=score,groups=groups)


def paired(a,b):
    x,y=a["score"],b["score"]
    check(x["spec"]==y["spec"] and x["owner"]!=y["owner"] and x["release"]==y["release"],"binding")
    rows=list(zip(x["scored"],y["scored"],strict=True))
    start=x["spec"]["first_ordinal"]
    check(len(rows)==x["spec"]["count"] and all(z["ordinal"]==w["ordinal"]==j
          for j,(z,w) in enumerate(rows,start)),"ordinals")
    groups=[]
    cursor=0
    for p,q in zip(a["groups"],b["groups"],strict=True):
        check(p["request"]==q["request"] and p["n"]==q["n"] and
              p["first"]==q["first"]==start+cursor,"unmatched packet")
        subset=rows[cursor:cursor+p["n"]]
        cursor+=p["n"]
        changed=sum(z["ids"]!=w["ids"] for z,w in subset)
        if changed or p["prefill"]!=q["prefill"]:
            groups.append(dict(first=p["first"],changed=changed,prefill=[p["prefill"],q["prefill"]],
                               steps=[p["steps"],q["steps"]],direct=[p["direct"],q["direct"]]))
    check(cursor==len(rows),"coverage")
    gaps=[[p["gap"] for p in arm["groups"]] for arm in (a,b)]
    return dict(context_gaps=gaps,apc_observed=False,arms=[x["owner"],y["owner"]],audits=[a["audit"],b["audit"]],count=cursor,
                changed=sum(r["changed"] for r in groups),packets=len(a["groups"]),exceptions=groups,
                finish_changes=sum(z["finish"]!=w["finish"] for z,w in rows),
                frozen_changes=sum(z["correct"]!=w["correct"] for z,w in rows),
                auxiliary_changes=sum(z["last"]!=w["last"] for z,w in rows),
                formal=False,lossless=False)


if __name__=="__main__":
    job,folder,index,first,second=sys.argv[1:]
    def arm(s):
        check(s in ("32A","64A","32B","64B"),"arm")
        return load(Path(job),Path(folder),int(s[:2]),s[-1],int(index))
    print(json.dumps(paired(arm(first),arm(second)),sort_keys=True,allow_nan=False))
