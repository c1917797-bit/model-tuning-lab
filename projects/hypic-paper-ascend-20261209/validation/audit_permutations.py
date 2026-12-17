"""Trace attribution for the three diagnostic C32 services; no performance waiver."""
from pathlib import Path
import argparse
import json

import audit_hypic_34 as gate
import audit_five as five
import check_sampler_trace as trace
from audit_hypic_34 import require, read, digest, sha


def run(args):
    legacy = five.evaluate(args.first, args.second, args.previous, args.inputs, args.tools)
    require(legacy["historical_five_reproduced"], "wrong original endpoints")
    original = {r["key"]: r for r in legacy["cases"]}
    prompts = gate.freeze(args.inputs)
    reader = gate.load_reader(args.tools)
    roots = list(map(gate.locate, [args.first, args.previous, args.native_a, args.native_b, args.plugin_b]))
    require(len(set(roots)) == len(roots), "duplicate arms")
    results = [gate.audit_arm(d,prompts,reader,d.name=="native") for d in roots]
    rows = [r[0] for r in results]
    require(all(r[1] == results[0][1] for r in results), "server condition")
    require(all(sha((d/"RUNTIME_IDENTITY.json").read_bytes()) == legacy["runtime_sha256"] for d in roots),
            "runtime drift")
    worker_sha=set()
    summaries=[]
    for i, d in enumerate(roots[2:]):
        plan=read(d/"ENTRY_PLAN.json")
        worker_sha.add(plan["observer_sha256"])
        hist=rows[0 if i==0 else 1]
        desired=sorted(trace.KEYS,key=lambda k:hist[k]["submit_ns"]+hist[k]["ttft_ns"])
        require(plan["requested_order"]==desired, "incorrect requested order")
        require(plan["candidate_installed"]==(i==2) and (d/"workers").exists()==(i==2),
                "candidate leakage")
        r=trace.check(d)
        frames=[json.loads(line) for line in (d/"trace"/"rank-0.jsonl").read_text().splitlines()]
        actual=[item["key"] for f in frames for item in f["rows"] if item["start"]==16128]
        require(sorted(actual)==trace.KEYS, "missing prefill starts")
        layout=[[[row[k] for k in trace.SCHEDULE if k!="rid"] for row in f["rows"]] for f in frames]
        submitted=sorted(trace.KEYS,key=lambda k:rows[i+2][k]["submit_ns"])
        for k,t in r["targets"].items():
            rec=original[k]
            t["historical_prefix_matches"] = rec["prefix_sha256"]==t["prefix_sha256"]
            t["matches_historical_token"]=[t["token_id"]==rec["ids"][a] for a in (0,2)]
            t["prefill"]=[[row["start"],row["length"]] for frame in frames for row in frame["rows"]
                          if row["key"]==k and row["done"]==0]
        r.update(order_swaps={k:[desired.index(k)+1,actual.index(k)+1] for k in actual
                              if desired.index(k)!=actual.index(k)}, submitted_as_planned=submitted==desired,
                 normalized_layout_sha256=digest(layout), first_server_order=actual,
                 identity_sha256=legacy["runtime_sha256"],
                 trace_sha256=[sha((d/"trace"/f"rank-{i}.jsonl").read_bytes()) for i in range(4)])
        summaries.append(r)
    require(len(worker_sha)==1 and worker_sha=={sha(Path(__file__).with_name("trace_bs.py").read_bytes())},
            "different observer")
    proof=gate.coverage(roots[-1]/"workers",rows[-1],prompts,five.SOURCE)
    checks={}
    for name,i,j in [("A1_vs_native_a",0,2),("B_vs_native_b",1,3),("B_vs_plugin_b",1,4),
                     ("native_orders",2,3),("same_requested_order",3,4)]:
        checks[name]=gate.compare(rows[i],rows[j])
    matches={}
    for key in original:
        x,y,z=[s["targets"][key] for s in summaries]
        matches[key] = dict(order_only_reproduced=x["historical_prefix_matches"] and y["historical_prefix_matches"]
                            and x["matches_historical_token"][0] and y["matches_historical_token"][1],
                            same_slot=y["slot"]==z["slot"],
                            logits_identical=y["raw_sha"]==z["raw_sha"],
                            same_prefill=y["prefill"]==z["prefill"],
                            same_draft=y["draft"]==z["draft"], same_role=y["role"]==z["role"],
                            same_prefix=y["prefix_sha256"]==z["prefix_sha256"],
                            same_token=y["token_id"]==z["token_id"])
    return dict(ordered_trace_only=True, formal_accepted=False, frozen_simultaneous_gate="unresolved",
                observer_sha256=worker_sha.pop(), arms=summaries, checks=checks, targets=matches,
                same_actual_layout=summaries[1]["normalized_layout_sha256"]==summaries[2]["normalized_layout_sha256"],
                coverage=proof)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("first","second","previous","native_a","native_b","plugin_b","inputs","tools"):
        p.add_argument(key,type=Path)
    result=run(p.parse_args())
    print(json.dumps(result,indent=2))
    if not result["checks"]["same_requested_order"]["full_token_match"]:
        raise SystemExit(2)
    if not result["same_actual_layout"] or not result["coverage"]["measured_requests_hit"]:
        raise SystemExit(3)
