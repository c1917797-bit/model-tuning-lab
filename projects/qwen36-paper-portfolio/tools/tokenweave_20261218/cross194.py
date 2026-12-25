"""Cross-check one rejected pair against another native service ceiling.

No prompt, answer bytes or token IDs are emitted. Never substitute the other
profile for the original reference or fold a retry into accuracy totals.
"""
from collections import Counter
import json
from itertools import zip_longest
from pathlib import Path
import sys
from align192 import geometry
from pair186 import audit,extract
from q64_audit import check,read,digest


def compare(aa,bb,ref):
    check(len(aa)==len(bb)==len(ref),"cross lengths")
    changed=[j for j,(a,b) in enumerate(zip(aa,bb,strict=True)) if a!=b]
    dist=Counter()
    for pos in changed:
        x,y,z=aa[pos],bb[pos],ref[pos]
        dist["A" if z==x else "B" if z==y else "other"]+=1
    return dict(changed=len(changed),matches=dict(dist),
                first=[next(i for i,(l,r) in enumerate(zip_longest(aa[j],bb[j]),1) if l!=r)
                       for j in changed])


def load(job,k,i,side):
    folder=job/str(k)/f"part-{i:03d}"
    score=read(folder/(side+".score.json"))
    root=job.parent/score["owner"]/("native" if side=="A" else "candidate")
    frames=geometry(root)
    rows=extract(job,folder,k,i,side,score)
    records=[]
    for f,sub in zip(frames,sorted(root.glob("batch-*")),strict=True):
        check(digest(sub/"REQUEST.json")==f["request"],"changed request")
        tokens=[c["token_ids"] for c in read(sub/"RESPONSE.json")["choices"]]
        records.append((f,tokens))
    return rows,records


def report(job,k,i,pin):
    pair=audit(job,k,i,pin)
    other=96-k
    triples=[load(job,k,i,side) for side in "AB"]+[load(job,other,i,"A")]
    packets=[]
    observed=[]
    for (a,x),(b,y),(c,z) in zip(*(p[1] for p in triples),strict=True):
        check(len(x)==len(y)==len(z) and a["first"]==b["first"]==c["first"]
              and a["request"]==b["request"]==c["request"],"different packets")
        diff=compare(x,y,z)
        if diff["changed"]:
            observed.extend(a["first"]+j for j,(l,r) in enumerate(zip(x,y,strict=True)) if l!=r)
            packets.append(dict(start=a["first"],diff=diff,
                prefill=[f["prefill"] for f in (a,b,c)],all_steps=[a==c,b==c]))
    check(observed==pair["different_ids"],"replay")
    focus=set(pair["frozen_lost"]+pair["frozen_won"])
    for key in ("explicit_loss","correct_to_length","correct_to_unparsed"):
        focus.update(pair["diagnostic_ordinals"].get(key,[]))
    cases=[]
    for a,b,c in zip(*(p[0] for p in triples),strict=True):
        j=a["ordinal"]
        if j in focus:
            check(j==b["ordinal"]==c["ordinal"] and a["request"]==b["request"]==c["request"],"row")
            f,t=next((f,t) for f,t in triples[0][1] if f["first"]<=j<f["first"]+len(t))
            pos=j-f["first"]
            other_ids=next(tokens[pos] for frame,tokens in triples[1][1] if frame["first"]==f["first"])
            first=next((idx for idx,(u,v) in enumerate(zip_longest(t[pos],other_ids),1) if u!=v),None)
            cases.append(dict(ordinal=j,first=first,other_A_matches=[w["ids"]==c["ids"] for w in (a,b)],
                details=[[w["length"],w["missing"],w["correct"],w["last"]] for w in (a,b)]))
    check(len(cases)==len(focus),"case accounting")
    return dict(profile=k,index=i,pin=pin,packets=packets,cases=cases,lossless=False)


if __name__=="__main__":
    job,k,i,pin=sys.argv[1:]
    print(json.dumps(report(Path(job),int(k),int(i),pin),sort_keys=True))
