"""Conditional main-stream wait savings from extracting AddNorm from AR on C.

Use with recheck28.sh share on the original evidence host only. This tests
a dependency-only change, before spending any further device time.
No statement about moving the compute durations via reduced contention.
"""
import json
from pathlib import Path
from statistics import median
import sys
from hashlib import sha256
from math import isfinite

RANKS = [
    "61dd7f40bc5f7f64720207f212dae2451c54b1e6ba39e7d5d4667f2fa9de3d00",
    "40e897ad26703123b2e5397828a0d71c1fd59a070e2c573db934ddca2839bf6c",
    "f4593e289200d142c042c0c7499f6f61df7904234224815be85fa7c10b578083",
    "ad80cb771e205a5beab73fc789682e913a6050e98826fefe5d572c1842d63f34"
]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def one(t):
    # First AR and first AddNorm have no predecessor pair to overlap.
    # An immediate recurrence can affect the five later waits at most.
    # Pretend every one of those waits is entirely free, even overhead.
    waits, main, comm = t["waits"],t["main"],t["comm"]
    require((len(waits),len(main),len(comm))==(6,9,6), "event scope")
    for group in (waits, main, comm):
        require(all(isfinite(item) and item>=0 for vec in group for item in vec), "invalid clock")
    for (a,b),(x,y,z) in zip(waits,comm):
        require(a<=b+.002 and x<=y+.002 and y<=z+.002 and z<=b+.002,"AR and wait order")
    def gap(j):
        a,b = main[j]
        c,d = main[j+3]
        require(a<=b+.002 and b<=c+.002 and c<=d+.002, "MLP execution order")
        return (b-a)-(d-c)
    gate, act, down = map(gap,range(3))
    return dict(wait0=max(0.,waits[0][1]-waits[0][0]),
                other_wait=sum(max(0.,b-a) for a,b in waits[1:]),
                addnorm=sum(max(0.,z-y) for _,y,z in comm[:5]),
                gate_delta=gate, act_delta=act, down_delta=down,
                mlp_delta=gate+act+down)


def run(owner):
    require(owner.name == "tw28-share.8gNeU6XW" and
            (owner/"exit_code").read_text().strip()=="0","wrong or open owner")
    tasks = []
    for rank,pin in enumerate(RANKS):
        raw=(owner/"results"/f"rank-{rank}.json").read_bytes()
        require(sha256(raw).hexdigest()==pin, "clock digest")
        d = json.loads(raw)
        frames = [f for f in d["frames"] if f["samples"]]
        require(d["rank"]==rank and d["physical"]==rank+2 and len(frames)==4,"workers")
        tasks.append(frames)
    result=[]
    for group in zip(*tasks):
        f=group[0]
        require(len(f["layout"]["pieces"])==3 and f["layout"]["pieces"][:2]==[f["layout"]["k"]]*2
                and f["layout"]["k"]==((f["layout"]["rows_examined"]+576)//1152)*384
                and all(g["layout"]==f["layout"] and len(g["samples"])==14 for g in group),
                "matching pieces")
        calls=[]
        cuts=[]
        for i in range(2,14):
            clocks=[g["samples"][i]["values"]["E"] for g in group]
            whole=[c["burst_ms"] for c in clocks]
            projected=[]
            for j,c in enumerate(clocks):
                require(len(c["timeline"])==6 and not any(c["failed"]), "arm E")
                rows=[one(t) for t in c["timeline"]]
                calls.extend(rows)
                projected.append(whole[j]-sum(r["other_wait"] for r in rows))
            cuts.append((max(whole)-max(projected))/6.)
        require(len(calls)==288,"count")
        result.append(dict(rows=f["layout"]["rows_examined"],piece_height=f["layout"]["k"],calls=len(calls),
                           typical={k:median(r[k] for r in calls) for k in calls[0]},
                           optimistic_wait_ms=median(cuts),
                           max_burst_reduction_ms_per_call=max(cuts),
                           screen_0261=median(cuts)>=.261))
    return dict(frames=result,comparison="E-only. Fixed event durations, all five later waits removed.",
                uninstrumented=False,throughput_claim=False,formal=False)


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,allow_nan=False))
