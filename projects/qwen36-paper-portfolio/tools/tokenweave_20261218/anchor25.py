"""Causal one-MTP-slot BA controls on the four complete gate25 trajectories."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import gate25 as gate
from gate25 import HERE, base, check, digest, private, SIDES

MODES=("native","roll_anchor","pad_anchor")
HELPERS=HERE.parent/"pressure02"
FROZEN=HERE.parent/"natural-q64.QArrOr70"/"private"/"frozen.json"


def advance(n,d,m,prior=None):
    """One side only. A rise resets even if still below the original anchor."""
    check(all(type(x) is int for x in (n,d,m)) and n>0,"invalid segment")
    gate.row25.policy("native",d,m,n)
    before=None if prior is None else prior["anchor"]
    prev=None if before is None else prior["d"]
    if n!=7168 or d>64 or d+n!=m:
        reason,anchor="ineligible",None
    elif before is None:
        reason,anchor="first",d
    elif d>prev:
        reason,anchor="rise",d
    elif before-d>2:
        reason,anchor="beyond_slot",d
    else:
        reason,anchor="hold",before
    gap=0 if anchor is None else anchor-d
    check(0<=gap<=2,"anchor gap")
    return dict(n=n,d=d,m=m,previous_d=prev,previous_anchor=before,
                reason=reason,anchor=anchor,gap=gap)


def decisions(row,prior):
    check(len(row["loc"])==len(SIDES),"side count")
    return {s:advance(row["q"],d,m,None if prior is None else prior["anchors"][s])
            for s,(d,m) in zip(SIDES,row["loc"])}


def schedule(rows):
    # Used only by the verifier. Workers never read planned anchor outputs.
    history={}
    timeline=[]
    for row in rows:
        key=row["key"]
        prev=history.get(key)
        check((prev is None)==(row["start"]==0),"anchor start")
        cur=decisions(row,prev)
        history[key]={"anchors":cur}
        timeline.append(cur)
    return timeline


def plan(h,f,extended=True):
    cfg=gate.plan(h,f,True)
    cfg.pop("pin")
    cfg["sources"].update({k:digest(HERE/k) for k in ("anchor25.py","anchor25_owner.sh")})
    cfg.update(arms=list(MODES),anchor_rule="q7168 trailing d<=64, reset on rise or gap>2",
               anchor_plan=schedule(cfg["rows"]))
    return dict(cfg,pin=base.identity(cfg))


def load_plan(path,pin):
    cfg=base.load_plan(path,pin)
    check(plan(HELPERS,FROZEN)["pin"]==pin,"independent anchor plan")
    return cfg


def placement(mode,d,m,n,step):
    check((step["n"],step["d"],step["m"])==(n,d,m) and mode in MODES,"anchor geometry")
    gap=step["gap"]
    if mode=="roll_anchor":
        return d,m,gap
    if mode=="pad_anchor":
        return d+gap,m+gap,0
    return d,m,0


def invoke(fn,anchors,*args,**bindings):
    # Gate visits A and R in order. Count invocations even for identical d,m.
    expected=[(s,k) for s in SIDES for k in MODES]
    def policy(mode,d,m,n):
        check(expected and expected[0][1]==mode,"policy call order")
        s,_=expected.pop(0)
        return placement(mode,d,m,n,anchors[s])
    local=private(fn,MODES=MODES,row25=SimpleNamespace(policy=policy),**bindings)
    result=local(*args)
    check(not expected,"incomplete policy coverage")
    return result


def probe(t,m,weights,row,prompt,previous):
    anchors=decisions(row,previous)
    event,current=invoke(gate.probe,anchors,t,m,weights,row,prompt,previous,
                         differences=private(gate.differences,MODES=MODES))
    current["anchors"]=anchors
    event["anchors"]=anchors
    return event,current


def audit_row(event,rank,logs,cmp,prior):
    anchors=decisions(event["row"],prior)
    check(base.identity(event["anchors"])==base.identity(anchors),"noncausal anchor")
    result=invoke(gate.audit_row,anchors,event,rank,logs,cmp,prior)
    return dict(result,anchors=anchors)


def audit(opt):
    cfg=load_plan(opt.plan,opt.pin)
    result=private(gate.audit,MODES=MODES,audit_row=audit_row,__file__=__file__)(opt)
    for rank in range(4):
        seq=[r["anchors"] for r in result["rows"] if r["rank"]==rank]
        check(seq==cfg["anchor_plan"],"rank anchor plan")
    return dict(result,anchor_rule=cfg["anchor_rule"],causal_geometry_verified=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","run","check","audit"))
    for name in ("helpers","plan","frozen","out"):
        cli.add_argument("--"+name,type=lambda s:Path(s).resolve(strict=True))
    cli.add_argument("--pin")
    cli.add_argument("--receipt")
    cli.add_argument("--all",action="store_true",help="All four prompts are always required")
    opt=cli.parse_args()
    if opt.action=="run":
        gate.conv24.native_identity=gate.device24.identify
        private(base.run,load_plan=load_plan,probe=probe)(opt.plan,opt.pin,opt.frozen,opt.out)
    elif opt.action=="check":
        load_plan(opt.plan,opt.pin)
    else:
        doc=plan(opt.helpers,opt.frozen) if opt.action=="plan" else audit(opt)
        print(json.dumps(doc,sort_keys=True,allow_nan=False))
