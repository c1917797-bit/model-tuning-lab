"""What fraction of observed changes could a fuller second step address?

A shape-only counterfactual, with no claims about tensor values. Require original
FIFO lengths to explain BOTH observed prefill steps. Do not infer APC reuse or
the actual per-worker row order from logs.
"""
import json
from pathlib import Path
import sys
from align192 import geometry
from q64_audit import check, digest, read


def second(prompts,frame,budget):
    if frame["gap"] or len(frame["prefill"])<2:
        return None
    (n,c,d,g),(m,e,r,h)=frame["prefill"][:2]
    sizes=list(map(len,prompts))
    if (d or g or n!=r or n+m>len(sizes) or c!=sum(sizes[:n]) or
            e!=sum(sizes[n:n+m]) or e+h>budget):
        return None
    total=h
    cap=0
    for length in sizes[n:]:
        if total+length>budget:
            break
        total+=length
        cap+=1
    return n,m,cap


def describe(prompts,a,b,budget):
    if a["prefill"]==b["prefill"] and a["gap"]==b["gap"]:
        return "same"
    if a["prefill"][0]!=b["prefill"][0]:
        return "first"
    left,right=[second(prompts,x,budget) for x in (a,b)]
    if not left or not right or left[2]!=right[2]:
        return "other"
    _,m,cap=left
    if m==cap and right[1]<m:
        return "B_short_only"
    if m<cap and right[1]==cap:
        return "A_short_only"
    return "other"


def census(job,proof,k,sha):
    summary=proof/f"summary{k}.json"
    check(digest(summary)==sha,"summary")
    record=read(summary)
    totals={}
    for i,pin in zip(range(20,record["through"]+1,3),record["proofs"],strict=True):
        path=proof/f"q{k}-{i:03d}.result.json"
        part=job/str(k)/f"part-{i:03d}"
        check(digest(path)==pin,"receipt")
        data=read(path)
        check(data["receipt"]==digest(part/"results.sha256") and data["profile"]==k,"changed")
        if i in record["unresolved"]:
            check(not data["different_ids"],"unresolved changes")
            continue
        roots=[]
        for a,folder in (("A","native"),("B","candidate")):
            root=job.parent/read(part/(a+".score.json"))["owner"]/folder
            argv=read(root/"ENTRY_PLAN.json")["argv"]
            check(argv[argv.index("--max-num-batched-tokens")+1]=="8064","budget")
            roots.append(root)
        logs=read(proof/f"q{k}-{i:03d}.shapes.json")["logs"]
        check([digest(x/"server.stdout") for x in roots]==logs,"logs")
        changed=set(data["different_ids"])
        for a,b in zip(*map(geometry,roots),strict=True):
            ordinal=a["first"]
            req=roots[0]/f"batch-{ordinal:05d}"/"REQUEST.json"
            check(ordinal==b["first"] and a["request"]==b["request"]==digest(req),"packet")
            prompts=read(req)["prompt"]
            what=describe(prompts,a,b,8064)
            count=len(changed.intersection(range(ordinal,ordinal+len(prompts))))
            target=totals.setdefault(what,[0,0])
            target[0]+=len(prompts)
            target[1]+=count
    rows=record["rows_and_changes"]
    check(totals["same"]==rows["same"] and
          [sum(x[j] for label,x in totals.items() if label!="same") for j in (0,1)]
          ==rows["different"],"denominator")
    return dict(profile=k,summary=sha,unknown=rows["unknown"],counts=totals)


if __name__=="__main__":
    job,proof,p32,p64=sys.argv[1:]
    print(json.dumps([census(Path(job),Path(proof),k,pin)
                      for k,pin in [(32,p32),(64,p64)]],sort_keys=True))
