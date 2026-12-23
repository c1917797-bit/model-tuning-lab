"""Derive a Q64 order hypothesis from first HTTP arrivals and reject inconsistent packet/engine traces."""
import json
from hashlib import sha256
from pathlib import Path
import struct
import sys
import free_compare as fc
from free_compare import check
import risk138 as rr

MEASURE="tw53-m1.wDAnx3gO/candidate"
BASE="q64cap-A-natural02.yGux2Bo8/native"
OBS=("tw41-c3b.DLbb60jg/Bobs","tw50-r2.0W2qwUEZ/Aobs")
N=65536
KEYS=fc.KEYS[2:]


def assign(frames,widths,order,length=N):
    check(len(order)==len(widths) and set(order)==set(widths),"request order")
    total=0
    starts={}
    expected=[[0,0] for _ in frames]
    for j,(p,c,d,g) in enumerate(frames):
        check((p>0)==(c>0) and 0<=c<length and d<=g<=2*d,"geometry")
        total+=c
        count=(frames[j+1][2]-expected[j+1][0]) if j+1<len(frames) else 0
        check(0<=count<=p and len(starts)+count<=len(order),"new completions")
        for _ in range(count):
            key=order[len(starts)]
            starts[key]=j
            check(total>=length*len(starts),"not enough prompt rows")
            packets=widths[key]
            check(packets and packets[0]==1 and set(packets)<={1,2},"packet width")
            check(j+len(packets)<=len(frames),"decode beyond end")
            for u in range(j+1,j+len(packets)):
                expected[u][0]+=1
                expected[u][1]+=1 if u==j+len(packets)-1 and packets[-1]==1 else 2
    check(total==length*len(order) and len(starts)==len(order),"prefill accounting")
    check(expected==[[d,g] for _,_,d,g in frames],"observed decode rows disagree")
    return starts


def records(root):
    doc=fc.read(root/"client/CLIENT_RESULT.json")
    rows={}
    for key,summary in zip(fc.KEYS,doc["warmups"]+doc["measured"],strict=True):
        rows[key]=fc.case(root/"client"/key,summary,N,key in KEYS)
    check(doc["concurrency"]==32 and len(set(v["response"] for v in rows.values()))==34,"arm")
    return rows


def geometry(root):
    lines=(root/"server.stdout").read_text(errors="replace")
    full=[list(map(int,t)) for t in rr.PAT.findall(lines)]
    check([x[0] for x in full]==list(range(len(full))) and len(full)==lines.count("Iteration("),"steps")
    i=next(i for i,(_,p,c,d,g) in enumerate(full) if i and p and d==0 and full[i-1][1]==0 and
           sum(k[2] for k in full[i:])==32*N)
    return [x[1:] for x in full[i:]]


def trace(root,frames,rows,starts):
    names={}
    for k in KEYS:
        prompt=fc.read(root/"client"/k/"request.json")["prompt"]
        names[sha256(struct.pack("<65536I",*prompt)).hexdigest()]=k
    check(len(names)==32,"duplicates")
    previous=None
    observed={}
    emitted={k:[] for k in KEYS}
    seen=[]
    for rank in range(4):
        head,*events=map(json.loads,(root/"q38_observe"/f"sample-{rank}.jsonl").read_bytes().splitlines())
        check(head["rank"]==rank and head["physical"]==rank+2 and len(events)>=len(frames),"rank")
        layout=[e["rows"] for e in events]
        check(previous is None or layout==previous,"cross-rank layout")
        previous=layout
        if rank:
            continue
        for j,(event,frame) in enumerate(zip(events[-len(frames):],frames,strict=True)):
            pre=[q for _,s,q,_ in event["rows"] if s<N]
            dec=[q for _,s,q,_ in event["rows"] if s>=N]
            check(frame==[len(pre),sum(pre),len(dec),sum(dec)],"trace geometry")
            for (key,s,q,_),item in zip(event["rows"],event["results"],strict=True):
                name=names[key]
                if name not in seen:
                    seen.append(name)
                if s+q>=N:
                    observed.setdefault(name,j)
                    emitted[name].append(item[0])
    check(observed==starts and all(rows[k]["widths"]==emitted[k] for k in KEYS),"worker starts")
    check(seen==list(starts),"first worker appearance")


def read(root,observed=False):
    rows=records(root)
    order=sorted(KEYS,key=lambda k:rows[k]["first"])
    check(len({rows[k]["first"] for k in order})==32,"tied starts")
    frames=geometry(root)
    starts=assign(frames,{k:rows[k]["widths"] for k in KEYS},order)
    if observed:
        trace(root,frames,rows,starts)
    return rows,frames,order


def compare(x,y):
    check(all(x[k]["request"]==y[k]["request"] for k in fc.KEYS),"changed prompt")
    splits={k:next(j for j,(a,b) in enumerate(zip(x[k]["ids"],y[k]["ids"]),1) if a!=b)
            for k in KEYS if x[k]["ids"]!=y[k]["ids"]}
    return dict(warm=sum(x[k]["ids"]==y[k]["ids"] for k in fc.KEYS[:2]),
        exact=32-len(splits),widths=sum(x[k]["widths"]==y[k]["widths"] for k in KEYS),
        first=splits)


if __name__=="__main__":
    r=Path(sys.argv[1]).resolve(strict=True).parent
    b,g,keys=read(r/MEASURE)
    print("B",len(g))
    for role in (*OBS,BASE):
        a,h,seq=read(r/role,role in OBS)
        ab=compare(a,b)
        print(role,len(h),sum(i==j for i,j in zip(seq,keys)),ab["exact"],ab["widths"])
