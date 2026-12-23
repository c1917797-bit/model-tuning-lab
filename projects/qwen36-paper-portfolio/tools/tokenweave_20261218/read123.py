"""Read the S123 state receipts alongside S60 and S109. No model or device access."""
from collections import Counter
import json
from pathlib import Path
import sys
import hhk123
from read102 import A_PINS, read, parse, pin

OLD = "tw109-chain.rJTTzjiN"
OLD_AUDIT = "8b7b59ac04c9cd86c23fe859bdeae0c88615b89b5d47862050587207306d4fa4"
LIVE = "tw123-hhk.uJtPU0YL"
LIVE_PLAN = "5aa787855f68de25ee45e546e072858dfd6ff0cf4c340936f636d8bdf1bfd559"
BASE = "tw60-c1a.XBCWi3SF"
NAMES = ("A60", "B109", "B123")
PAIRS = ((0, 2), (1, 2), (0, 1))
KEYS = [(i, f) for i in range(64) for f in (("k","v") if i%4==3 else ("ssm","conv"))]


def need(ok, what):
    if not ok:
        raise ValueError("S123 "+what)


def compatible(row):
    # Compare logical depth in request order. Page addresses are local to one process.
    return (row["step"], row["layout"], row["mode"], row["page"], row["replay"],
            row["active_bytes"], row["metadata_groups"], row["channels"],
            [(len(ids),depth) for ids,depth in row["sequence"]])


def score(rows, rank, hits, counts, first):
    a=rows[0]
    step=a["step"]
    need(all(compatible(row)==compatible(a) for row in rows), "logical coordinates differ")
    group="HHK" if step in hits else a["mode"]
    for states, key in zip(zip(*(row["states"] for row in rows),strict=True), KEYS, strict=True):
        layer,field=key
        need(all(z[:3]==states[0][:3] and tuple(z[:2])==key and pin(z[3])
                 for z in states), "bad state key")
        for i,j in PAIRS:
            name=NAMES[i]+"_"+NAMES[j]
            table=counts.setdefault(name,Counter())
            table["checked"]+=1
            if group=="HHK":
                table["active"]+=1
                table["active_"+field]+=1
            if states[i][3]!=states[j][3]:
                table["diff"]+=1
                table["diff_"+field]+=1
                table["diff_mode_"+group]+=1
                where=(step, layer, rank, field, group)
                first[name]=min(first.get(name,where),where)


def review(d, digest):
    need(pin(digest),"invalid audit pin")
    entries=[d/OLD,d/LIVE]
    read(entries[1]/"launch.sha256",LIVE_PLAN)
    docs=[parse(read(p/"audit.json",h)) for p,h in zip(entries,(OLD_AUDIT,digest))]
    owners=[BASE,"tw109-path.lFYJ3Whc","tw123-live.IKAbmJoa"]
    for idx,doc in enumerate(docs):
        need(doc["owner"]==owners[idx+1] and doc["cache"]["steps"]==849
             and doc["depth"]["ok"] and not doc["formal"]
             and not doc["numerical_gate_passed"] and doc["diagnostic_exit"]==2,
             "diagnostic identity")
        gates=doc["comparison"]["gates"]
        need(all(gates[k] for k in ("layout","events","worker_order","output"))
             and doc["comparison"]["measured_exact"]==32
             and doc["comparison"]["warm_exact"]==2,"unsynchronized diagnostic")
    roots=[d.parent/x/y for x,y in zip(owners,("Aobs","Bobs","Bobs"))]
    info=hhk123.read(roots[2])
    need(info==docs[1]["hhk123"] and info["active"],"no HHK evidence")
    journal=[parse(l) for l in read(roots[2]/"hhk123-r0.jsonl").splitlines()]
    hits={x["step"]:x for x in journal if x["taken"]}
    need(all(x["count"]==x["taken"]==48 for x in hits.values()),"partial coverage")
    counts,first={},{}
    physical=Counter()
    for rank in range(4):
        key="rank-%d.jsonl"%rank
        pins=[A_PINS[rank]]+[x["cache"]["trace_sha256"][key] for x in docs]
        traces=[read(x/"q38_cache41"/key,p).splitlines() for x,p in zip(roots,pins)]
        need(all(len(x)==850 and parse(x[0])["rank"]==rank for x in traces),"incomplete rank")
        for step in range(1,850):
            rows=[parse(trace[step]) for trace in traces]
            need(rows[0]["step"]==step,"wrong index")
            if step in hits:
                need(rows[2]["mode"]=="NONE" and rows[2]["layout"]==hits[step]["layout"],
                     "unbound hook")
            score(rows,rank,hits,counts,first)
            for i,j in PAIRS:
                if rows[i]["slots"]!=rows[j]["slots"]:
                    physical[NAMES[i]+"_"+NAMES[j]]+=1
    for doc,key in zip(docs,("A60_B109","A60_B123")):
        diff=doc["raw_comparison"]["differences"]
        need(all(counts[key]["diff_"+field]==diff.get(field,0)
                 for field in ("ssm","conv","k","v")), "original comparison mismatch")
    cu=Counter("+".join(str(n) for n in x["widths"] if n>2) for x in hits.values())
    return dict(steps=849,layout_aligned=True,active_steps=len(hits),
                active_span=[min(hits),max(hits)],active_length_histogram=cu,
                comparing="target active writes only, whole layer-by-rank digests",
                address_different_rank_steps=physical,pairs=counts,
                first_order=["step","layer","rank","field","mode_or_active"],first=first,
                formal=False,numerical_gate_passed=False,timing_authorized=False)


if __name__=="__main__":
    print(json.dumps(review(Path(sys.argv[1]).resolve(strict=True),sys.argv[2]),
                     allow_nan=False,sort_keys=True))
