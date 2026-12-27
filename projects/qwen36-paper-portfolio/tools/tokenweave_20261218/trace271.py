"""Read the two changed S264 packets. Do not equate FIFO projections with worker observations."""
from collections import Counter
import json
from pathlib import Path
import sys
from tree262 import signature,trees
from pair262 import check,digest,read


def estimate(lengths,frame):
    reuse=[(n-1)//896*896 for n in lengths]
    check(len(lengths)==32 and sum(reuse)==frame["gap"],"reuse not identifiable")
    sizes=[n-r for n,r in zip(lengths,reuse,strict=True)]
    spans=[]
    for j,(count,prefill,decode,generation) in enumerate(frame["prefill"],1):
        block=sizes[len(spans):len(spans)+count]
        check(0<count==len(block) and sum(block)==prefill and decode<=len(spans)
              and decode<=generation<=decode*2,"non-FIFO or chunked")
        pos=generation
        for n in block:
            spans.append((j,pos,pos+n,generation+prefill))
            pos+=n
    check(len(spans)==32,"coverage")
    return spans


def possible(step):
    p,c,d,g=step
    n=c+g
    return bool(p and d and 7168<=n<=8064 and n%2==0)


def review(job,prior,history,index):
    from cross213 import rows,first_diff
    check(index in (17,116),"cohort")
    grade=read(prior/f"grade{index}.json")
    trial=read(job/f"result{index}.json")
    check(digest(job/f"result{index}.json")==grade["audit"] and grade["owner"]==trial["owner"]
          and trial["proof"]["direct_calls"]==0,"trial")
    home=job.parent
    native=home if index==116 else home.parent/"continuation-48h-20261224T090302Z.xcQBvQAK"
    roots=[native/grade["A"]["owner"]/"native",home/trial["owner"]/"candidate"]
    (frames,a),(actual,b)=map(rows,roots)
    check(len(a)==384 and list(a)==list(b) and len(frames)==len(actual)==12,"coverage")
    flip=[i for i in a if a[i]!=b[i]]
    check(flip==trial["versus_AB"][0]["different"],"responses")
    classes=trees(history)
    affected=[]
    for f,g in zip(frames,actual,strict=True):
        check((f["request"],f["first"])==(g["request"],g["first"]),"inputs")
        start=f["first"]
        if not any(start<=i<start+32 for i in flip):
            continue
        path=f"batch-{start:05d}"
        prompts=read(roots[0]/path/"REQUEST.json")["prompt"]
        lengths=list(map(len,prompts))
        pairs=[]
        if index==116:
            pairs=list(zip(estimate(lengths,f),estimate(lengths,g),strict=True))
        events=[]
        for i in range(start,start+32):
            if i not in flip:
                continue
            left,right=a[i][0],b[i][0]
            pos=first_diff(left,right)
            check(pos and a[i][1] in ("stop","length") and b[i][1] in ("stop","length"),"sequences")
            x=dict(ordinal=i,first=pos,lengths=[len(left),len(right)],stop=[a[i][1],b[i][1]])
            if pairs:
                pair=pairs[i-start]
                signatures=[[signature(j,n,classes) for j in range(lo,hi)] for _,lo,hi,n in pair]
                x.update(projected=pair,tree_change_rows=sum(l!=r for l,r in zip(*signatures,strict=True)))
            events.append(x)
        affected.append(dict(first=start,request=f["request"],response=[digest(d/path/"RESPONSE.json") for d in roots],
                             prefill=[f["prefill"],g["prefill"]],gap=[f["gap"],g["gap"]],
                             eligible_shape=[possible(s) for s in g["prefill"]],
                             distribution=dict(Counter("first" if e["first"]==1 else "later" for e in events)),
                             events=events))
    check(len(affected)==1 and len(affected[0]["events"])==len(flip),"unexplained changes")
    return dict(affected[0],job=grade["owner"],native=grade["A"]["owner"],grade=digest(prior/f"grade{index}.json"),
                observed_worker_order=False,formal=False,lossless=False)


if __name__=="__main__":
    print(json.dumps({str(i):review(*map(Path,sys.argv[1:]),i) for i in (17,116)},sort_keys=True,allow_nan=False))
