"""Offline two-boundary specialization of HA-NPU section 6. Never time a formal arm here."""
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

PATHS = {"".join(q) for q in itertools.product("TH","TH","KV")}
NATIVE, FIXED = "THK", "HHK"


def need(ok, what):
    if not ok:
        raise ValueError(what)


def solve(norm, pack, tail):
    # D1(a) = cost of normalization in layout a.
    # D2(b,s) = min_a D1(a) + transform(a,b,s).
    # D3(VK) restores the externally required order.
    stage = {}
    for code, cost in pack.items():
        tail_key = code[1:]
        stage[tail_key] = min(stage.get(tail_key,(math.inf,"")), (norm[code[0]] + cost,code[0]))
    value,last = min((score + tail[k],k) for k,(score,_) in stage.items())
    return stage[last][1] + last, value


def plan(frames):
    feasible = [p for p in sorted(PATHS) if all(f[p]["ok"] for f in frames)]
    need(NATIVE in feasible and FIXED in feasible,"invalid known controls")
    norm = {a:median(f[p]["edges"][0] for p in feasible if p[0]==a for f in frames)
            for a in {p[0] for p in feasible}}
    pack = {p:median(f[p]["edges"][1] for f in frames) for p in feasible}
    tail = {k:median(f[p]["edges"][2] for p in feasible if p[1:]==k for f in frames)
            for k in {p[1:] for p in feasible}}
    selected, estimate = solve(norm,pack,tail)
    return dict(selected=selected, estimate_ms=estimate, norm=norm, pack=pack, tail=tail)


def read(arm):
    entry = json.loads((arm/"ENTRY_PLAN.json").read_bytes())
    need((arm.parent/"exit_code").read_text().strip()=="0" and not entry["formal_comparison"],"owner")
    for name,pin in entry["plugin_hashes"].items():
        need(hashlib.sha256((arm/"site"/name).read_bytes()).hexdigest()==pin,"deployed file")
    streams, pids = [],set()
    for rank in range(4):
        f = arm/"q38_ha_layout"/f"rank-{rank}.jsonl"
        events = [json.loads(line) for line in f.read_bytes().splitlines()]
        need(all(e["rank"]==rank for e in events),"rank")
        head = events.pop(0)
        need(head["event"]=="init" and set(head["paths"])==PATHS
             and head["plugin"]==entry["plugin_hashes"]["ha_layout.py"],"identity")
        pids.add(head["pid"])
        need(len(events)==140,"not all 70 mixed steps")
        streams.append(events)
    need(len(pids)==4,"workers")
    matches = re.findall(r"Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, "
                         r"(\d+) generation requests, (\d+) generation tokens, iteration elapsed time:",
                         (arm/"server.stdout").read_text(errors="replace"))
    timeline = [(int(p)+int(d),int(q)+int(g),int(q)) for _,p,q,d,g in matches if int(p) and int(d)]
    need(len(timeline)==70,"unexpected server mixed steps")
    rejected={}
    for i,(requests,scheduled,tokens) in enumerate(timeline):
        rows = [r[2*i] for r in streams]
        for r,c in zip(rows,[x[2*i+1] for x in streams]):
            need(r["event"]=="cost" and c["event"]=="closed" and r["step"]==c["step"]==i+1
                 and r["call"]==1+i%48 and c["calls"]==48 and r["tokens"]==tokens
                 and c["scheduled"]==scheduled and c["requests"]==requests
                 and r["sequences"]==rows[0]["sequences"] and set(r["tests"])==PATHS,"alignment")
        result = {}
        for p in PATHS:
            tests = [r["tests"][p] for r in rows]
            if any("workspace_error" in t for t in tests):
                need(p not in (NATIVE,FIXED),"invalid known control")
                rejected.setdefault(p,i+1)
                need(all(t=={"workspace_error":161002,"rejected_at":rejected[p]} for t in tests),
                     "inconsistent workspace rejection")
                result[p]=dict(ok=False,rejected_at=rejected[p])
                continue
            need(p not in rejected,"reused a rejected path")
            for t in tests:
                need(len(t["ok"])==len(t["ms"])==4 and all(type(b) is bool for b in t["ok"])
                     and all(math.isfinite(x) and x>=0 for x in t["ms"]) and math.isfinite(t["total"])
                     and t["total"]>0 and abs(sum(t["ms"])-t["total"])<0.1,"time or bits")
            result[p] = dict(ok=all(all(t["ok"]) for t in tests),
                             total=max(t["total"] for t in tests),
                             edges=[max(sum(t["ms"][a:b]) for t in tests) for a,b in [(0,1),(1,2),(2,4)]])
        yield (tokens,rows[0]["sequences"]), result


def audit(arm):
    frames=list(read(arm))
    rejected={p:f["rejected_at"] for p,f in frames[-1][1].items() if "rejected_at" in f}
    fails={p:sum(not f[p]["ok"] and "rejected_at" not in f[p] for _,f in frames) for p in sorted(PATHS)}
    need(not fails[NATIVE] and not fails[FIXED],"known control mismatch")
    # Exclude step 1 from timing only. Freeze the table before inspecting
    # deployment failures. Never re-fit it to make a holdout failure disappear.
    train,test = frames[1:33], frames[33:]
    choices = {k:plan([f for key,f in train if key==k]) for k in sorted({k for k,_ in train})}
    chosen = [choices.get(k,{"selected":NATIVE})["selected"] for k,_ in test]
    safe = all(f[p]["ok"] for p,(_,f) in zip(chosen,test))
    # The worker caches a workspace refusal by *path*, even across shapes.
    # Check every table entry, including ones never reached in held-out steps.
    selected_paths = {v["selected"] for v in choices.values()}
    refused = {p:step for p,step in rejected.items() if p in selected_paths}
    mismatches = []
    for step,(key,f) in enumerate(frames,1):
        path = choices.get(key,{"selected":NATIVE})["selected"]
        if not f[path]["ok"] and "rejected_at" not in f[path]:
            mismatches.append(dict(step=step,key=str(key),path=path))
    # Absence of coverage is not a successful candidate trial. HHK is already
    # the fixed head-first control, not an incremental layout specialization.
    seen = sum(k in choices for k,_ in test)
    non_native = sum(p!=NATIVE for p in chosen)
    specialized = sum(p not in (NATIVE,FIXED) for p in chosen)
    times = {p:sum(f[p]["total"] for _,f in test) for p in (NATIVE,FIXED)}
    if safe:
        times["planned"]=sum(f[p]["total"] for p,(_,f) in zip(chosen,test))
    return dict(served="native",formal=False,warm=1,calibration=len(train),holdout=len(test),
                workspace_rejected_at=rejected, mismatch_frames=fails, tp4_selected_exact=safe,
                tp4_selected_exact_scope="held-out shadow samples including native fallback",
                deployment_safe=not refused and not mismatches,
                deployment_scope="frozen table on sampled keys only; all served outputs are native",
                selected_mismatch_steps=mismatches, selected_rejected_at=refused,
                heldout_seen_frames=seen, heldout_non_native_frames=non_native,
                heldout_specialized_frames=specialized,
                heldout_non_native_exact=safe if non_native else None,
                heldout_specialized_exact=safe if specialized else None,
                selected_counts=Counter(chosen),
                unseen_shapes=len(test)-seen,heldout_ms=times,
                wins_vs_fixed=sum(f[p]["total"]<f[FIXED]["total"] for p,(_,f) in zip(chosen,test)) if safe else None,
                plans={str(k):v for k,v in choices.items()})


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),sort_keys=True,allow_nan=False))
