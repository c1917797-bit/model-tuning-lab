"""Input-only screen for a full second FIFO wave. No serving changes or predictions of token IDs."""
from collections import Counter
import json
from pathlib import Path
import sys
from q64_audit import read,digest,check
from matrix197 import packets

MATRIX="979dbfb66d1e4ef5cf3adc8f15efe01c26e8107ae1bbfedde406eef75f62178e"


def full(prompts,budget):
    # First request is dispatched immediately. Then one MTP1 decode slot takes two rows.
    sizes=list(map(len,prompts))
    if len(sizes)!=32 or not all(0<x<=budget for x in sizes):
        return None
    n=0
    used=2
    for size in sizes[1:]:
        if used+size>budget:
            break
        used+=size
        n+=1
    if n==0:
        return None
    plan=[(1,sizes[0]),(n,used-2)]
    if n<31:
        tail=sum(sizes[n+1:])
        if tail+2*(n+1)>budget:
            return None
        plan.append((31-n,tail))
    return plan


def matches(frame,plan):
    return not frame["gap"] and [(n,c) for n,c,_,_ in frame["prefill"]]==plan


def screen(n):
    path=n/"tw197-read.tylRxRLv/matrix77.json"
    check(digest(path)==MATRIX,"matrix")
    prior=read(path)
    job=n/"tw180-release.PXYluumt"
    out={}
    for k in (32,64):
        tally=Counter()
        tags={}
        summary=prior["summaries"][str(k)]
        for idx,key in zip(summary["indices"],summary["receipts"],strict=True):
            part=job/str(k)/f"part-{idx:03d}"
            check(digest(part/"results.sha256")==key,"receipt")
            aa,bb=[read(part/(a+".score.json")) for a in "AB"]
            x,y=[packets(job,k,idx,a) for a in "AB"]
            source=job.parent/aa["owner"]/"native"
            argv=read(source/"ENTRY_PLAN.json")["argv"]
            check(argv[argv.index("--max-num-batched-tokens")+1]=="8064" and
                  argv[argv.index("--max-num-seqs")+1]=="32","capacity")
            for a,b in zip(aa["scored"],bb["scored"],strict=True):
                j=a["ordinal"]
                check(j==b["ordinal"],"order")
                label="unknown"
                if j in x and j in y:
                    f,g=x[j],y[j]
                    check(f["first"]==g["first"] and f["request"]==g["request"],"alignment")
                    start=f["first"]
                    if start not in tags:
                        req=source/("batch-%05d"%start)/"REQUEST.json"
                        check(digest(req)==f["request"],"request")
                        plan=full(read(req)["prompt"],8064)
                        tags[start]="unsupported" if plan is None else (
                            ("neither","B_only","A_only","both")[2*matches(f,plan)+matches(g,plan)])
                    label=tags[start]
                tally[label]+=1
                if a["ids"]!=b["ids"]:
                    tally[label+"_changed"]+=1
        check(sum(v for key,v in tally.items() if not key.endswith("_changed"))==summary["count"]
              and sum(v for key,v in tally.items() if key.endswith("_changed"))==summary["count"]-summary["exact"],
              "coverage")
        out[str(k)]=dict(counts=tally,packet071={j:tags[j] for j in (8939,9099,9131,9227)})
    return out


if __name__=="__main__":
    print(json.dumps(screen(Path(sys.argv[1])),sort_keys=True))
