"""S126. Check aligned S60/S123/S126 active state and re-audit the 822 observers."""
from collections import Counter
import json
from pathlib import Path
import sys
from types import FunctionType

import read123 as prev
from read102 import A_PINS, parse, pin, read
import shadow126


STAGE = "tw126-cycle.xRa1gixe"
PLAN = "f32401e4739ffca1bc004d8ceffb1dc8ffc43c92e2d6475543a37b400652d1e5"
PRIOR = "398f47ebddd110cd61db0a42f04c50d0c5917c62fddf2591e43def0ef339de41"
OWNERS = (prev.BASE, "tw123-live.IKAbmJoa", "tw126-cycle.IgrlOrWq")
NAMES = ("A60", "B123", "B126")
# Preserve the original scoring rules with a private namespace for these three peers.
score = FunctionType(prev.score.__code__, dict(vars(prev), NAMES=NAMES))


def need(ok, what):
    if not ok:
        raise ValueError("S126 "+what)


def aligned(doc, name):
    comp=doc["comparison"]
    need(doc["owner"]==name and doc["cache"]["steps"]==849
         and doc["depth"]["ok"] and not doc["formal"]
         and not doc["numerical_gate_passed"] and doc["diagnostic_exit"]==2,
         "diagnostic identity")
    need(all(comp["gates"][k] for k in ("layout","events","worker_order","output"))
         and comp["measured_exact"]==32 and comp["warm_exact"]==2
         and comp["matched_measured"]==16384 and comp["matched_warmup"]==1024,
         "unaligned diagnostic")


def report_shadow(observed):
    need(observed["calls"]==64 and all(r["ready"] for r in observed["ranks"])
         and [r["rank"] for r in observed["ranks"]]==list(range(4)),"chain incomplete")
    rows=[]
    for rank in observed["ranks"]:
        for item in rank["layers"]:
            ctrl=item["control"]
            refs={}
            for tag,cmp in ctrl.items():
                refs[tag]=dict(equal_inputs=cmp["logical_inputs_equal"],
                               same_table=cmp["table_equal"],native=cmp["native"]["score"],
                               shadow_exact=sum(not ids for ids in cmp["shadow"]),
                               shadow_rows=sorted({i for ids in cmp["shadow"] for i in ids}))
            delta=[d["live"] for d in item["differences"]]
            rows.append(dict(rank=rank["rank"],layer=item["layer"],control=refs,
                             finite=item["finite"],score_variants=item["unique_scores"],
                             lse_variants=item["unique_lse"],lse_shape=item["lse_shape"],
                             live_exact=sum(not d["words"] for d in delta),
                             live_words=[d["words"] for d in delta],
                             live_rows=sorted({i for d in delta for i in d["rows"]}),
                             chain=item["native"]))
    return dict(calls=64,live_exact=sum(r["live_exact"] for r in rows),
                finite=observed["finite"],repeat_stable=observed["repeat_stable"],
                controls={k:dict(equal_inputs=sum(r["control"][k]["equal_inputs"] for r in rows),
                    exact=sum(r["control"][k]["shadow_exact"] for r in rows),
                    native_exact=sum(not r["control"][k]["native"] for r in rows))
                    for k in ("a69","a72")},rows=rows)


def review(stage, digest):
    need(pin(digest) and stage.name==STAGE and stage.resolve(strict=True)==stage,"stage")
    prior=stage.parent/prev.LIVE
    docs=[]
    for entry,plan,audit,owner in zip((prior,stage),(prev.LIVE_PLAN,PLAN),
                                      (PRIOR,digest),OWNERS[1:],strict=True):
        read(entry/"launch.sha256",plan)
        doc=parse(read(entry/"audit.json",audit))
        aligned(doc,owner)
        docs.append(doc)
    roots=[stage.parent.parent/x/y for x,y in zip(OWNERS,("Aobs","Bobs","Bobs"))]
    observed=shadow126.read(roots[2])
    need(observed["chain109"]==docs[1]["chain126"],"chain pin")
    shadow=report_shadow(observed)
    import attach126
    for k,v in attach126.read(roots[2]).items():
        need(docs[1][k]==v,"live tally "+k)
    rows=[parse(l) for l in read(roots[2]/"hhk123-r0.jsonl").splitlines()]
    hits={x["step"]:x for x in rows if x["taken"]}
    need(list(hits)==list(range(524,592)) and all(x["count"]==48 and
         x["taken"]==(45 if step in range(532,579,3) else 48) for step,x in hits.items()),
         "coverage")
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
            for i,j in prev.PAIRS:
                if rows[i]["slots"]!=rows[j]["slots"]:
                    physical[NAMES[i]+"_"+NAMES[j]]+=1
    for doc,key in zip(docs,("A60_B123","A60_B126")):
        diff=doc["raw_comparison"]["differences"]
        need(all(counts[key]["diff_"+field]==diff.get(field,0)
                 for field in ("ssm","conv","k","v")), "state totals")
    return dict(owner=OWNERS[-1],steps=849,layout_aligned=True,active_steps=len(hits),
                active_span=[min(hits),max(hits)],shadow=shadow,
                comparing="target active writes only, whole layer-by-rank digests",
                address_different_rank_steps=physical,pairs=counts,
                first_order=["step","layer","rank","field","mode_or_active"],first=first,
                formal=False,numerical_gate_passed=False,timing_authorized=False)


if __name__=="__main__":
    print(json.dumps(review(Path(sys.argv[1]),sys.argv[2]),allow_nan=False,sort_keys=True))
