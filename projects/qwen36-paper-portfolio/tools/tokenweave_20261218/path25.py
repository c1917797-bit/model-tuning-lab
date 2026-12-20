"""Verify the repeated-offset rule by matching whole device trajectories.

No per-segment mixing. A trajectory is eligible only if both schedules and
all 11 segments select the very same geometry as one recorded policy. The
first-layer BA holdout remains separate and never supplies recurrent states.
"""
from collections import Counter
import json
from pathlib import Path
import sys
import hold25 as rules
from hold25 import base,check,digest

HERE=Path(__file__).resolve().parent


def branch(rows):
    schedules={}
    for i,side in enumerate(base.LABELS):
        hist=[(r["start"],r["q"],0,*r["loc"][i],1) for r in rows]
        schedules[side]=rules.decide(hist)
    def matches(mode):
        return all(v["two"]==(0 if mode=="native" else v["one"])
                   for arm in schedules.values() for v in arm.values())
    if matches("native"):
        return "native"
    if matches("pad_anchor"):
        return "pad_anchor"
    return None


def replay(held,anchor,plan):
    check(held["formal"] is anchor["formal"] is False and
          anchor["all_native_endpoints"] and anchor["causal_geometry_verified"] and
          anchor["pin"]==plan["pin"] and anchor["observed_locality"],"endpoints")
    check(set(plan["keys"])==rules.DEV and len(anchor["rows"])==176,"development set")
    routes={}
    totals=Counter()
    for key in sorted(rules.DEV):
        rows=[r for r in plan["rows"] if r["key"]==key]
        arm=branch(rows)
        check(arm is not None and len(rows)==11,"unmeasured composite")
        actual=[p for p in anchor["rows"] if p["key"]==key]
        check(len(actual)==44 and {(p["rank"],p["start"]) for p in actual}==
              {(r,s["start"]) for s in rows for r in range(4)},"whole paths")
        counts=Counter()
        for p in actual:
            z=p["policies"][arm]
            counts.update({k:int(v) for k,v in z.items() if type(v) is bool})
        check(dict(counts,segments=44)==anchor["summary"][key][arm],"counts")
        routes[key]=dict(whole_pair=arm,counts=counts)
        totals.update(counts)
    return dict(pairs=routes,totals=totals,held_ba=held["summary"]["held"]["two"],
                independent_fla_holdout=False,formal=False,numerical_gate_passed=False,
                limitation="Retrospective selection by geometry in the four development requests only")


if __name__=="__main__":
    one,two=sys.argv[1:]
    paths=[HERE/("tw25-"+tag+"-audit.json") for tag in ("h","a")]
    check(list(map(digest,paths))==[one,two],"audit hashes")
    cfg=json.loads((HERE/"anchor25-plan.json").read_bytes())
    pin=cfg.pop("pin")
    check(pin==base.identity(cfg),"plan hash")
    result=replay(*(json.loads(p.read_bytes()) for p in paths),dict(cfg,pin=pin))
    print(json.dumps(dict(result,hold_sha=one,anchor_sha=two),sort_keys=True,allow_nan=False))
