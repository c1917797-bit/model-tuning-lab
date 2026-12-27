"""Compare real worker prompt slices across independent native TP4 services."""
import json
from hashlib import sha256
from pathlib import Path
import re
import subprocess as sp
import sys
from collections import Counter


def check(ok,why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def stamp(ids):
    return sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()


def expected(root):
    prompts={}
    for path in sorted(root.glob("batch-*")):
        first=int(path.name.split("-")[-1])
        for i,p in enumerate(read(path/"REQUEST.json")["prompt"]):
            key=stamp(p)
            check(key not in prompts,"ambiguous prompt")
            prompts[key]=(first+i,len(p))
    check(sorted(j for j,_ in prompts.values())==list(range(15435,15525)),"scored range")
    return prompts


def index(records,rank,groups,prompts):
    check(len(records)==len(groups)+1 and len({r["pid"] for r in records})==1,"worker lifetime")
    check(all(r["rank"]==rank for r in records),"rank")
    out={}
    for row,group in zip(records[:-1],groups,strict=True):
        spans=row["spans"]
        n=sum(row["counts"])
        check(sorted(s[0] for s in spans)==sorted(group),"prompt hashes at worker")
        last=0
        for i,(key,lo,hi) in enumerate(spans):
            j,width=prompts[key]
            check(j not in out and last<=lo<hi<=n and hi-lo==width,"worker rows")
            last=hi
            points={}
            for name,event in row["observed"].items():
                hashes=event["hashes"]
                check(len(hashes)==len(spans) and len(hashes[i])==2 and event["height"]>=n
                      and all(re.fullmatch("[a-f0-9]{64}",s) for s in hashes[i]),"digest")
                points[name]=(event["width"],*hashes[i])
            check(points,"no events")
            out[j]=([lo,hi,n],points)
    check(len(out)==90,"coverage")
    return out


def load(job,role):
    receipt=read(job/f"audit{role}.json")
    owner=job.parent/receipt["owner"]
    check(receipt["role"]==role and receipt["exact"]==90 and receipt["full_steps"]
          and receipt["manifest"]==digest(owner/"SHA256SUMS") and receipt["launch"]==digest(job/"launch.sha256")
          and read(owner/"exit_code")==0,"replay")
    sp.run(["sha256sum","-c","--quiet","SHA256SUMS"],check=True,cwd=owner)
    root=owner/"diagnostic"
    env=read(root/"ENTRY_PLAN.json")["plugin_env"]
    check("q38_weave" not in env["VLLM_PLUGINS"] and env["Q191_INPUT_SHA"]==digest(root/"input.json")
          and digest(root/"control/q262_probe.py")==digest(job/"proj262.py"),"observer")
    prompts=expected(root)
    groups=[g for packet in read(root/"input.json")[:-1] for g in packet]
    paths=[root/f"observer-{r}.jsonl" for r in range(4)]
    ranks=[index([json.loads(l) for l in p.read_bytes().splitlines()],rank,groups,prompts)
           for rank,p in enumerate(paths)]
    check(all([k[0] for k in r.values()]==[k[0] for k in ranks[0].values()] for r in ranks),"row agreement")
    return prompts,ranks,[digest(p) for p in paths],receipt["changed"]


def compare(job):
    p,a,ah,base=load(job,"A")
    t,b,bh,affected=load(job,"D")
    check(p==t and not base and len(affected)==20,"references")
    names=list(a[0][15435][1])
    check(len(names)==46 and "0.out.tp" in names and "3.down.tp" in names,"hook coverage")
    for role in (a,b):
        for j in a[0]:
            for rank in role:
                check(list(rank[j][1])==names,"op sequence")
            for name in names:
                if name.endswith(".tp"):
                    check(len({r[j][1][name] for r in role})==1,"TP output differs across ranks")
    def contrast(idx):
        counts=Counter()
        first={}
        focus={}
        for j in sorted(a[0]):
            changes={}
            for key in names:
                match=[]
                for rank in range(4):
                    left=a[rank][j][1][key]
                    right=b[rank][j][1][key]
                    check(left[0]==right[0],"tensor width")
                    if left[idx]!=right[idx]:
                        match.append(rank)
                if match:
                    counts[key]+=1
                    changes[key]=match
            first[j]=next(iter(changes),None)
            if j in (15468,15478):
                focus[j]=dict(rows=[a[0][j][0],b[0][j][0]],first=first[j],
                              changed_in_first_block={k:v for k,v in changes.items() if k.startswith("0.")},
                              first_changed_keys=list(changes)[:4])
        check(all(first[i] is None for i in range(15435,15467)),"identical control")
        return dict(total=sum(bool(v) for v in first.values()),counts=counts,focus=focus,
                    first_counts=Counter(v or "same" for v in first.values()),
                    first_among_changed={j:first[j] for j in affected})
    return dict(observers=[ah,bh],ranks=4,requests=90,events=names,complete=contrast(1),last=contrast(2),
                formal=False,lossless=False)


if __name__=="__main__":
    print(json.dumps(compare(Path(sys.argv[1])),sort_keys=True))
