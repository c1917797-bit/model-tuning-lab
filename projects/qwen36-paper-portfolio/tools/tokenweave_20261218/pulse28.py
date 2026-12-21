"""TokenWeave partial deferral: enqueue AR1.2 just after GateUp0, before
SwiGLU0. No forced wait on main. The three AR1 / three AR2 groups and
their ordering are unchanged. Compare against join25.C on four real frames.
Only MAIN runs pulse28_owner.sh. Do not mix with overlap26's Down0 variant.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import ModuleType

import overlap26 as o
from overlap26 import (g, j, xy, screen, check, sha, identity, HERE,
                       instantiate, FRAMES, edit)

FROZEN = {"overlap26.py":"c6a6f3958beebc8cfc0fcf9890c13c169c40a65230d6f0c3ba730de085e0466f",
          "overlap26_owner.sh":"cc4ca479a96a9b1e39d2c77f5be26c497855f7ae1cd0fdad57b5dd63fd4639ba",
          "gatecost26.py":"9ecc93c75543dcb720f690d924eea5d82e9d8a2e44e786ee0466513543cf3bc5"}



def flows_for(layout):
    flows,pins,route=j.programs(layout)
    raw=Path(flows["A"].__file__).read_bytes()
    check(sha256(raw).hexdigest()==xy.LEAN,"parent")
    anchor='            if packed_out and key == "res2":'
    src=edit(raw.decode(),anchor,o.MERGE+anchor)
    check(sha256(src.encode()).hexdigest()==pins["C"],"control source")
    # Retain O2 producer and residual until enqueue installs h["producer"].
    src=edit(src,'            enqueue(i, "1", a, r)',
              '''            if i == 2:
                deferred = (a, r)
            else:
                enqueue(i, "1", a, r)''')
    gate='            up = linear(h["value"], d["wup"])'
    act='            activation = t.ops.npu.npu_swiglu(up)'
    src=edit(src,gate+"\n"+act,gate+'''
            if i == 0:
                enqueue(2, "1", *deferred)
                del deferred
'''+act)
    delayed=ModuleType("pulse28_D")
    vars(delayed).update(route=route,scatter=screen.scatter)
    exec(compile(src,"<pulse28.D>","exec"),vars(delayed))
    control=flows["C"]
    check(delayed.reference is control.reference and
          delayed.RESTORE==control.RESTORE=="select","binding")
    return {"C":control,"D":delayed},dict(C=pins["C"],D=sha256(src.encode()).hexdigest())


def plan(root,rank=None):
    check(Path(o.__file__).resolve()==HERE/"overlap26.py" and
          Path(__file__).resolve()==HERE/"pulse28.py","protocol import")
    for f,h in FROZEN.items():
        check(sha(HERE/f)==h,"protocol drift "+f)
    prev,frames=g.plan(root,rank)
    pins=None
    for layout in prev["layouts"].values():
        _,actual=flows_for(layout)
        check(actual["C"]==prev["parent_core_sha256"] and actual["D"]!=actual["C"] and
              (pins is None or actual==pins) and layout["pieces"][0]==layout["pieces"][1],
              "sources or shapes")
        pins=actual
    cfg=dict(prev,stage="pulse28",gatecost_pin=prev["pin"],variants=pins,
             arms=list(o.ARMS),order=[o.order(i) for i in range(o.N)],collectives=list(o.STAGES),
             dependencies={"C":"O2->AR1.2","D":"GateUp0->AR1.2"},
             observed_arms=list(o.OBS),controls=["C","D"],instrumented={"E":"C","F":"D"},
             threshold_both_clocks_ms=screen.MIN_MS,no_regular_peak_growth=True)
    for key in ("pin","control_arm","observed_arm","targets_ms"):
        cfg.pop(key)
    cfg["sources"].update({f:sha(HERE/f) for f in (*FROZEN,"pulse28.py","pulse28_owner.sh")})
    cfg["pin"]=identity(cfg)
    return cfg,frames


def validate(row,arm):
    check(arm in o.OBS,"instrumented arm")
    # Common timing and causal checks, excluding overlap26's Down0 dependency.
    o.validate(row,"E")
    if arm=="F":
        check(row["comm"][2][0]>=row["main"][0][1]-0.002,"AR1.2 reached GateUp0 early")


bind=instantiate(o.bind,flows_for=flows_for)
preflight=instantiate(o.preflight,bind=bind,validate=validate)
measure=instantiate(o.measure,bind=bind)


class Session(g.Session):
    def __init__(self,root,rank):
        self.cfg,self.frames=plan(root,rank)
        self.passed=0

    execute=instantiate(g.Session.execute,preflight=preflight,measure=measure)


run=instantiate(g.run,Session=Session)


def summarize(cfg,geom,workers):
    row=instantiate(o.summarize,validate=validate)(cfg,geom,workers)
    row["uninstrumented_promising"]=j.worth(row["pairs"]["D_vs_C"])
    return row


def audit(root,out,pin):
    report=instantiate(o.audit,plan=plan,summarize=summarize)(root,out,pin)
    report["eligible_for_holdout"]=report["all_frames_uninstrumented_promising"]
    report["causal_scope"]="Issue AR1.2 after GateUp0, before SwiGLU0. All downstream costs included."
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate",type=Path)
    p.add_argument("results",type=Path,nargs="?")
    p.add_argument("--out",type=Path)
    p.add_argument("--pin")
    args=p.parse_args()
    if args.out:
        check(args.pin and not args.results,"run requires a frozen plan")
        run(args.candidate,args.out,args.pin)
    else:
        check(bool(args.results)==bool(args.pin),"audit requires a frozen plan")
        obj=audit(args.candidate,args.results,args.pin) if args.results else plan(args.candidate)[0]
        print(json.dumps(obj,sort_keys=True,allow_nan=False))
