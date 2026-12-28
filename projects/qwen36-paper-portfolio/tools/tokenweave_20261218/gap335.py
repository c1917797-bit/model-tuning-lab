"""Look for robust FIFO boundaries in actual visible prefixes. Diagnostic, never applied."""
from pathlib import Path
import json
import subprocess as sp
import sys

from audit334 import audit, digest, need, read, rows
from align192 import geometry
import hops287

TRACE = "3af0e51eeff7a109c94c6ca9d61c729157bf312fa5a4eeeccaaf9cc66afb79b2"
COMPLETE = "6e54ab559d846a7d5f8f696aa3e7b1617cb017d32d2ed727632f299866b1256d"


def peak(v):
    need(all(x>=0 for x in v),"negative duration")
    if not v or v.count(max(v))!=1 or not max(v):
        return None
    return 1+v.index(max(v))


def observe(poll,put,visible,first_pop):
    # No consideration of arrivals after the actual second drain started.
    need(len(poll)==len(put)>1 and 0<=visible<len(put), "length")
    if first_pop!=1 or visible<2:
        return None
    stop = visible+1
    admitted = put[1:stop]
    gap = [b-a for a,b in zip(admitted,admitted[1:])]
    wait = poll[2:stop]
    p,q = peak(wait),peak(gap)
    return dict(poll=p,interval=q,agree=p is not None and p==q,
                poll_max_ns=max(wait),interval_max_ns=max(gap),visible=visible)


def record(first,obs,a,b):
    if obs is None:
        return dict(first=first,eligible=False)
    return dict(first=first,eligible=True,observed=b,reference=a,**obs)


def trial(l,proof):
    job=l/"tw333-trace.6kh0lA1N"
    doc=audit(job)
    need((json.dumps(doc,sort_keys=True)+"\n").encode()==proof.read_bytes() and
         digest(proof)==COMPLETE,"latest audit")
    root=l/doc["owner"]/"candidate"
    rx=rows(root/"q333_recv.bin")
    out=[]
    cursor=0
    for first,packet,ref in zip((15435,15467,15499),doc["packets"][:3],doc["original"]["prefill"],strict=True):
        group=rx[cursor:cursor+packet["count"]]
        cursor+=len(group)
        obs=observe([v[4]-v[3] for v in group],[v[7] for v in group],packet["before_second"],
                    packet["drained"][0])
        out.append(record(first,obs,ref,packet["scheduled"]))
    return out


def controls(l):
    job=l/"tw287-path.UEgHPX8I"
    need(digest(job/"audit.json")==TRACE,"old timing")
    doc=read(job/"audit.json")
    root=l/doc["owner"]/"candidate"
    need(digest(root.parent/"candidate.sha256")==doc["manifest"],"owner")
    sp.run(["sha256sum","--quiet","-c","candidate.sha256"],cwd=root.parent,check=True)
    need(hops287.inspect(root,doc)==doc["receiver"],"timing pair")
    events=hops287.decode((root/"socket.bin").read_bytes())
    logs=[json.loads(line) for line in (root/"arrival.jsonl").read_bytes().splitlines()]
    clocks={r["step"]:r["begin"] for r in logs}
    steps=[(r["step"],put) for r in logs for put,_ in r["arrivals"]]
    old=l.parent/"continuation-48h-20261224T090302Z.xcQBvQAK"
    part=old/"tw180-release.PXYluumt/32/part-071"
    need(digest(part/"results.sha256")==doc["reference"],"historical pair")
    original=old/read(part/"A.score.json")["owner"]/"native"
    out=[]
    for j,(a,b) in enumerate(zip(geometry(original),geometry(root),strict=True)):
        start=32*j
        first=a["first"]
        need((first,a["request"])==(b["first"],b["request"]) and
             first==doc["segments"]["waves"][j]["first"],"inputs")
        g=steps[start:start+32]
        taken=sum(s==g[0][0] for s,_ in g)
        at=clocks[g[0][0]+1]
        visible=sum(t<=at for _,t in g[1:])
        need(visible+1==doc["segments"]["waves"][j]["ready"] and taken==1,"queue binding")
        obs=observe([v[4]-v[3] for v in events[start:start+32]],[t for _,t in g],visible,taken)
        out.append(record(first,obs,[z[0] for z in a["prefill"]],[z[0] for z in b["prefill"]]))
    need(len(out)==12,"negative control")
    return out


if __name__=="__main__":
    l,proof=map(Path,sys.argv[1:])
    print(json.dumps(dict(controls=controls(l),current=trial(l,proof),
                          post_hoc=True,applied=False,formal=False,lossless=False),sort_keys=True))
