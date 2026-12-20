"""Retrospective use of complete TP4 paths only. No FLA run on the holdout."""
from collections import Counter
import json
from pathlib import Path
import sys
import hold25 as rules
from hold25 import base,check,digest

HERE=Path(__file__).resolve().parent
GATE="b5b8d8c466ddeb85d94b4419aa4421369e6890b4e232afcd67169572451c8706"


def route(rows):
    # A and R must use the same recorded arm at every segment and rank.
    result={"native","ceil4"}
    for i,side in enumerate(base.LABELS):
        hist=[(r["start"],r["q"],0,*r["loc"][i],1) for r in rows]
        choices=rules.decide(hist)
        for r in rows:
            d,m=r["loc"][i]
            gap=choices.get(r["start"],{}).get("two",0)
            result={mode for mode in result
                    if rules.row25.policy(mode,d,m,r["q"])==(d+gap,m+gap,0)}
    if "native" in result:
        return "native"
    return "ceil4" if "ceil4" in result else None


def audit(owner,receipt,held):
    path=HERE/"tw25-g-audit.json"
    check(digest(path)==GATE,"endpoint digest")
    doc=json.loads(path.read_bytes())
    cfg=base.load_plan(HERE/"gate25-plan.json",doc["pin"])
    check(doc["all_native_endpoints"] and doc["observed_locality"] and set(cfg["keys"])==rules.DEV,
          "parent")
    real=HERE/"tw25-s-clean.json"
    check(digest(real)==receipt,"single-chip report")
    test=json.loads(real.read_bytes())
    check(held.name==test["owner"] and digest(held/"sequential.jsonl")==test["source_sha"]
          and test["measured_tp4"] is False and doc["owner"]==owner.name,"bindings")
    shard=None
    observations={}
    for event in map(json.loads,(held/"sequential.jsonl").read_bytes().splitlines()):
        if "shard" in event:
            shard=event["shard"]
        elif event["row"]["key"] in rules.DEV:
            r=event["row"]
            observations[shard,r["key"],r["start"]]=event["arms"]
    choices={k:route([r for r in cfg["rows"] if r["key"]==k]) for k in sorted(rules.DEV)}
    check(None not in choices.values(),"no unbroken route")
    n=0
    visited=set()
    for rank in range(4):
        trace=owner/"results"/f"rank-{rank}.jsonl"
        check(digest(trace)==doc["traces"][trace.name],"TP4 trace")
        _,*events=map(json.loads,trace.read_bytes().splitlines())
        for event in events:
            r=event["row"]
            pair=(rank,r["key"],r["start"])
            if pair not in observations:
                continue
            visited.add(pair)
            for s,z in observations[pair].items():
                arms=event["sides"][s]["arms"]
                check(z["native"]==arms["native"]["hashes"]["ba"] and
                      z["checks"]["two"]["sha"]==arms[choices[r["key"]]]["hashes"]["ba"],
                      "single-chip and four-chip BA disagree")
                n+=1
    check(n>0 and visited==set(observations),"incomplete comparison")
    counts=Counter()
    for key,mode in choices.items():
        counts.update(doc["summary"][key][mode])
    check(counts["segments"]==176,"paths")
    return dict(choices=choices,counts=counts,verified_side_checks=n,retrospective=True,
                development_only=True,held_fla_tested=False,numerical_gate_passed=False,
                formal=False,parent=GATE,single_receipt=receipt)


if __name__=="__main__":
    owner,pin,held=sys.argv[1:]
    print(json.dumps(audit(Path(owner),pin,Path(held)),sort_keys=True,allow_nan=False))
