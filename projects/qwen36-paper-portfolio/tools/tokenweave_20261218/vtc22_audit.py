"""Reconcile VTC direct writes with the three-piece service and four real ranks."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import vtc22 as v

PIN="fdef49e6db2bea0074245c2355da6bb392fea6fb25478edcde417d419a615326"


def require(ok, label):
    if not ok:
        raise ValueError(label)


def rows(data,rank,mode,pid):
    head,bound,*logged=data
    require(head==dict(event="init",mode=mode,sha=PIN,native=v.PINS,pid=pid,
                       physical=rank+2,logical=rank,rank=rank),"source or rank")
    require(bound==dict(event="bound",rank=rank,layers=list(v.LAYERS)) and logged,"layers")
    for step,r in enumerate(logged,1):
        require((r["event"],r["rank"],r["step"])==("mixed",rank,step) and
                0<r["spec"]<=r["requests"]<=32 and 0<r["scheduled"]<=8064,
                "step coverage")
        require(r["calls"]==list(v.LAYERS) and
                [i for i in v.LAYERS if i in r["hits"]]==r["hits"] and
                sum(r["fallback"].values())+len(r["hits"])==48,"unexpected layer calls")
        require(r["readbacks"] in (0,1) and not r["failed"] and
                r["checked"]==(len(r["hits"]) if mode=="verify" else 0),"numerical check")
        if r["hits"]:
            s,p,i,j=r["shape"]
            require(s>0 and p>0 and s+p==r["scheduled"] and
                    (i,j) in ((0,s),(p,0)) and r["readbacks"]==1,"index proof")
    return [{k:x for k,x in row.items() if k!="rank"} for row in logged]


def inspect(root,report,mode):
    require(mode in ("verify","measure") and report["owner"]==root.name and
            report["mode"]==mode and report["pins"]["vtc22.py"]==PIN and
            report["eligible_steps"]>0 and
            report["boundary_checks"]==(report["eligible_steps"]*4*189 if mode=="verify" else 0),
            "missing projection receipt")
    folder=root/"candidate"/"q38_weave"
    hashes={}
    base=None
    for rank in range(4):
        f=folder/"vtc22"/f"vtc22-{rank}.jsonl"
        with (folder/f"rank-{rank}.jsonl").open() as fp:
            pid=json.loads(next(fp))["pid"]
        blob=f.read_bytes()
        hashes[f.name]=hashlib.sha256(blob).hexdigest()
        records=rows([json.loads(l) for l in blob.splitlines()],rank,mode,pid)
        require(base is None or base==records,"cross-rank drift")
        base=records
    shapes=Counter()
    fallback=Counter()
    for r in base:
        fallback.update(r["fallback"])
        if r["hits"]:
            shapes[",".join(map(str,r["shape"]))]+=len(r["hits"])
    return dict(owner=root.name,mode=mode,steps=len(base),completed_steps=sum(
        len(r["hits"])==48 for r in base),direct_calls=4*sum(shapes.values()),
        verified_calls=4*sum(r["checked"] for r in base),shape_layer_counts_per_rank=shapes,
        readbacks_per_rank=sum(r["readbacks"] for r in base),fallback_per_rank=fallback,
        sha256=hashes,formal=False)


if __name__=="__main__":
    path=Path(sys.argv[2])
    report=json.loads(path.read_bytes())
    doc=inspect(Path(sys.argv[1]),report,report["mode"])
    print(json.dumps(doc,sort_keys=True))
    if not doc["direct_calls"]:
        raise SystemExit(2)
