"""Read the real S127 FIA path, S126/S60 alignment and independent replays.

Inputs stay on the original evidence host. The extra S97 native calls have
only query and output row hashes. Their KV inputs are not established.
"""
from collections import Counter
import json
from pathlib import Path
import sys
from types import FunctionType

import read109 as chain
import read123 as prev
from read102 import A_PINS, read, parse, pin
import cross126, route127, shadow126

STAGE="tw127-active.9L294e92"
PLAN="3f32c24b56ec33d67f34c4534cec7010a11d03e6cf7ee67c27296a6359ca9595"
OWNER="tw127-ragged.BtdujHsI"
OLD="30a8521cf98168ddc94c0ad2aa1c2ca1b52be13578152b6afa07c84b622e41e4"
EAGER="tw97-shadow.F0xQenji"
DIGEST97=["d9a8faa9299cd948c994dab0584c925b119b3577de3e8deef2c1f64050ea446c","92f289b796dd1cb3ef80224cfcd234ed2a59f8536ee783079e17689625b133b2","9a0005c2d75d6bb2166bc0e95898caafe6813480dc586f2a6f9348ddd29c509d","29014b15026f836403f5b4824bbb7b8bccaf3dddd0b68fd41250245447a8fdfa"]
NAMES=("A60","B126","B127")
score=FunctionType(prev.score.__code__,dict(vars(prev),NAMES=NAMES))


def need(ok,what):
    if not ok:
        raise ValueError("S127 "+what)


def call_summary(c, controls, old):
    i=c["layer"]
    need(i in (3,11,15) and old["layer"]==i and len(old["rows"])==5,"S97 frame")
    ref=shadow126.layer(c,True,controls)
    native=c["native127"]
    score=c["snap"]["score"]
    q=c["snap"]["query"]
    live=c["active127"]
    need(live["score"]==score and len(native)==2 and len(score)==25 and
         all(len(x)==25 and all(map(pin,x)) for x in [*old["rows"],*native,q,score]),"score")
    v1=[chain.different(score,s) for s in native]
    path=ref["native"]
    need([d.get("score",[]) for d in path["trial_differences"][1:]]==v1,"original replay")
    same_lse=sum(live["lse"]["sha256"]==t["lse"]["sha256"] for t in c["shadow126"]["trials"])
    same_score=sum(d["live"]["words"]==0 for d in ref["differences"])
    return dict(layer=i,finite=ref["finite"] and not live["nonfinite"] and
                not live["lse"]["nonfinite"],shadow_lse_equal=same_lse,
                shadow_score_equal=same_score,shadow_distinct=ref["unique_scores"],
                native_repeat_rows=chain.different(*native),v1_vs_live=v1,
                downstream=path["trial_differences"],links_broken=path["broken_links"],
                historical_inputs={tag:dict(logical=comp["logical_inputs_equal"],
                   same_table=comp["table_equal"],differences=comp["native"])
                   for tag,comp in ref["control"].items()},
                historical_97=dict(query_diff=chain.different(q,old["rows"][4]),
                    v1_score_diff=[chain.different(score,old["rows"][k]) for k in (0,3)],
                    kv_verified=False))


def chains(stage,doc,prior):
    scope=stage.parent.parent
    root=scope/OWNER/"Bobs"
    observations={}
    groups={3:[],11:[],15:[]}
    for rank in range(4):
        key="chain109-r%d.jsonl"%rank
        entry,=chain.read(root/key,doc["chain126"][rank])
        before,=chain.read(scope/cross126.OWNERS[-1]/"Bobs"/key,prior["chain126"][rank])
        need(entry["ready"] and entry["rank"]==before["rank"]==rank and
             entry["step"]==before["step"]==822 and
             entry["layout"]==before["layout"]==chain.LAYOUT and
             entry["plugin"]==before["plugin"] and
             [v["layer"] for v in entry["calls"]]==[3,11,15],"target and S126")
        raw=chain.read(scope/EAGER/"Bobs"/("split97-r%d.jsonl"%rank),DIGEST97[rank])
        old,=[r for r in raw if r["step"]==822 and r["layout"]==chain.LAYOUT]
        need(old["rank"]==rank and old["shadow"] and
             [x["layer"] for x in old["calls"]]==list(range(3,64,4)),"S97 identity")
        controls={"B126":before}
        for tag,(name,pins) in zip(("A69","R72"),chain.CONTROL.items(),strict=True):
            raw=chain.read(scope/name/"Aobs/q38_tap69"/("rank-%d.jsonl"%rank),pins[rank])
            a,=[r for r in raw if r["step"]==822 and r["layout"]==chain.LAYOUT]
            need(a["mode"]=="NONE" and not a["candidate"] and a["rank"]==rank
                 and a["physical"]==rank+2,"native")
            controls[tag]=a
        need(all([v["layer"] for v in a["calls"]]==[3,11] for a in controls.values()),
             "control layers")
        observations[rank]=[]
        for j,c in enumerate(entry["calls"]):
            refs={k:v["calls"][j] for k,v in controls.items()} if j<2 else {}
            i=c["layer"]
            groups[i].append(c)
            observations[rank].append(call_summary(c,refs,old["calls"][i//4]))
    rows=[r for rank in observations.values() for r in rank]
    return dict(step=822,sites=len(rows),finite=all(r["finite"] for r in rows),
                equal_v1=sum(not d for x in rows for d in x["v1_vs_live"]),
                equal_v2=sum(x["shadow_score_equal"] for x in rows),
                equal_lse=sum(x["shadow_lse_equal"] for x in rows),
                equal_v1_repeats=sum(not x["native_repeat_rows"] for x in rows),
                unchanged_anchor=sum(not x["downstream"][0] for x in rows),
                across_ranks={i:chain.check_group(g) for i,g in groups.items()},ranks=observations)


def compare(stage,doc,prior):
    for record,name in zip((prior,doc),(cross126.OWNERS[-1],OWNER)):
        cross126.aligned(record,name)
    roots=[stage.parent.parent/name/tag for name,tag in
           ((prev.BASE,"Aobs"),(cross126.OWNERS[-1],"Bobs"),(OWNER,"Bobs"))]
    hits=set(range(524,592))
    counts,first={},{}
    physical=Counter()
    for rank in range(4):
        key="rank-%d.jsonl"%rank
        pins=[A_PINS[rank]]+[x["cache"]["trace_sha256"][key] for x in (prior,doc)]
        traces=[read(x/"q38_cache41"/key,p).splitlines() for x,p in zip(roots,pins)]
        need(all(len(x)==850 and parse(x[0])["rank"]==rank for x in traces),"incomplete rank")
        for step in range(1,850):
            rows=[parse(trace[step]) for trace in traces]
            need(rows[0]["step"]==step,"wrong index")
            score(rows,rank,hits,counts,first)
            for i,j in prev.PAIRS:
                if rows[i]["slots"]!=rows[j]["slots"]:
                    physical[NAMES[i]+"_"+NAMES[j]]+=1
    for report,key in zip((prior,doc),("A60_B126","A60_B127")):
        diff=report["raw_comparison"]["differences"]
        need(all(counts[key]["diff_"+field]==diff.get(field,0)
                 for field in ("ssm","conv","k","v")), "state totals")
    return dict(first=first,pairs=counts,address_different_rank_steps=physical,
                first_order=["step","layer","rank","field","mode_or_active"])


def review(stage,seal):
    need(stage.name==STAGE and stage.resolve(strict=True)==stage and pin(seal),"binding")
    read(stage/"launch.sha256",PLAN)
    doc=parse(read(stage/"audit.json",seal))
    before=parse(read(stage.parent/cross126.STAGE/"audit.json",OLD))
    need(doc["owner"]==OWNER and doc["diagnostic_exit"]==2
         and not doc["formal"] and not doc["numerical_gate_passed"],"status")
    root=stage.parent.parent/OWNER/"Bobs"
    live=route127.read(root)
    need(all(x==doc[k] for k,x in live.items()) and doc["route127"]["calls"]>0,
         "S127 dispatcher")
    need(live["hhk123"]["steps"]==68 and live["hhk123"]["taken"]==12864,"mix")
    journal=[parse(l) for l in read(root/"hhk123-r0.jsonl",live["hhk123"]["ranks"][0]["sha256"]).splitlines()]
    need([r["step"] for r in journal]==list(range(524,592)),"coverage")
    return dict(state=compare(stage,doc,before),chain=chains(stage,doc,before),
                active=doc["route127"]["ranks"][0]["active_steps"],
                formal=False,timing_authorized=False,numerical_gate_passed=False)


if __name__=="__main__":
    print(json.dumps(review(Path(sys.argv[1]),sys.argv[2]),allow_nan=False,sort_keys=True))
