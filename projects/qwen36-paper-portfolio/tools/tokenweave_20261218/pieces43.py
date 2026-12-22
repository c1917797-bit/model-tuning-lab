"""Identify which projections coincide with HCCL in the audited S43 frames.

Compute on each rank and clock separately. No global device clock is assumed.
The F arm removes cross-stream overlap but changes launch timing, occupancy
and memory residency. Paired duration differences are not causal savings.
"""
from pathlib import Path
from statistics import median
import json
import sys
import sensitivity43 as lib


def paired(e,f,op):
    size=lambda p:p[1]-p[0]
    def overlap(x,intervals):
        return sum(max(0.,min(x[1],b)-max(x[0],a)) for a,b in intervals)
    x,y=lib.nodes(e)[op][:2],lib.nodes(f)[op][:2]
    h=overlap(x,[(a,b) for a,b,_ in e["comm"]])
    n=overlap(x,[(b,c) for _,b,c in e["comm"]])
    z=overlap(y,[(a,c) for a,_,c in f["comm"]])
    lib.need(z<=.002 and h+n<=size(x)+.002,"overlap accounting")
    return dict(concurrent=size(x),serial=size(y),delta=size(x)-size(y),
                hccl=h,norm=n)


def summarize(pairs):
    matrix=[]
    for op in ("o","gate","act","down","q"):
        for i in range(3):
            values=[paired(e,f,(op,i)) for e,f in pairs]
            row={k:median(x[k] for x in values) for k in values[0]}
            row.update(op=op,piece=i,slower=sum(x["delta"]>0 for x in values),
                       overlap_count=sum(x["hccl"]>.002 for x in values),count=len(values))
            matrix.append(row)
    return matrix


def analyze(owner,report,pin):
    check=lib.run(owner,report,pin)
    doc=lib.read(report,pin)
    records=[lib.read(owner/"results"/f"rank-{i}.json",sha)["frames"][4:]
             for i,sha in enumerate(doc["ranks_sha256"])]
    rows=[]
    for frame,group in zip(check["frames"],zip(*records)):
        pairs=[]
        for rank in group:
            for sample in rank["samples"][2:]:
                v=sample["values"]
                pairs.extend(zip(v["E"]["timeline"],v["F"]["timeline"]))
        lib.need(len(pairs)==4*12*6,"pair count")
        m=frame["rows"]
        rows.append(dict(rows=m,pieces=doc["config"]["layouts"][str(m)]["pieces"],
                         clocks=summarize(pairs)))
    return dict(scope="Q32_only",formal=False,projected_speedup=False,times="ms",
                owner=owner.name,audit_sha256=pin,frames=rows)


if __name__=="__main__":
    print(json.dumps(analyze(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]),sort_keys=True,allow_nan=False))
