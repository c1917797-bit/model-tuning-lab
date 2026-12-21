"""Last XY-Serve §5.3 interior-cut screen for the four frozen TP4 projections.

Control C, F = 64 rows per zone moved from piece zero to piece one, G = 96.
Reuses mix27's actual full-chain gate and independent reader, not its results.
No serving or BA execution. Use sweep27_owner.sh via MAIN only.
"""
import argparse
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from types import ModuleType

import mix27 as m
from mix27 import check,xy,j,g,screen,HERE,FRAMES,instantiate,identity,edit

SHIFT={"C":0,"F":-768,"G":-1152}
ARMS=tuple(SHIFT)
ORDERS=list(permutations(ARMS))
FROZEN={"mix27.py":"dce957fb4cd58a34a1266dbb67606e0d66980df0b68b765f0140fda2eb54f279",
        "mix27_owner.sh":"bb235f426718ba6f1e7d141127563b75f58bc329a76667c56c6dd115f3cc6964"}
# These are the only new geometries. Keep the third piece identical to C.
ALLOWED={2304:((1536,3072),(1152,3456)),2688:((1920,3456),(1536,3840))}


def sequence(i):
    return list(ORDERS[(i-m.WARM)%len(ORDERS)])


def describe(n,k,delta):
    check(n in {v[2] for v in FRAMES} and k==xy.tri21_flow.width(n) and
          delta in SHIFT.values(),"unknown cut or frame")
    if delta==0:
        return m.describe(n,k,0)
    first,second=ALLOWED[k][0 if delta==-768 else 1]
    check((first,second)==(k+delta,k-delta) and first%384==second%384==0
          and n-2*k>=1536,"unapproved geometry")
    pieces=[first,second,n-2*k]
    spans=[]
    inverse=[]
    for zone in range(12):
        start=(n*zone+11)//12
        end=(n*(zone+1)+11)//12
        widths=(first//12,second//12,end-start-k//6)
        offsets=(zone*widths[0],zone*widths[1],start-zone*(k//6))
        for i,(offset,width) in enumerate(zip(offsets,widths)):
            check(width>0 and 0<=offset<=pieces[i]-width,"empty or invalid run")
            spans.append([i,offset,width])
            pos=sum(pieces[:i])+offset
            inverse.extend(range(pos,pos+width))
    check(sorted(inverse)==list(range(n)),"restore coverage")
    return dict(pieces=pieces,logical=spans),inverse


def variant(raw,delta,route):
    check(delta in (-768,-1152),"unscreened displacement")
    src=edit(raw,"    m = k//12\n    rows = [r for offset in (0,m) for start in range(0,2*k,2*m)\n"
                 "            for r in combined[start+offset:start+offset+m]]",
             f'''    m = k//12
    first = (k{delta:+d})//12
    if not 0 < first < 2*m or k%384:
        raise ValueError("unapproved cut")
    rows = [r for lo,hi in ((0,first),(first,2*m)) for start in range(0,2*k,2*m)
            for r in combined[start+lo:start+hi]]''')
    src=edit(src,"(cut,cut,n-2*cut)",f"(cut{delta:+d},cut{-delta:+d},n-2*cut)")
    src=edit(src,"(idx[:k], idx[k:2*k], idx[2*k:])",
             f"(idx[:k{delta:+d}], idx[k{delta:+d}:2*k], idx[2*k:])")
    ns=ModuleType("sweep27_"+str(delta))
    vars(ns).update(route=route,scatter=screen.scatter)
    exec(compile(src,"<sweep27.compute>","exec"),vars(ns))
    check(ns.RESTORE=="select" and ns.reference is xy.base.control,"binding")
    return ns,sha256(src.encode()).hexdigest()


certify=instantiate(m.certify,describe=describe)
programs=instantiate(m.programs,ARMS=ARMS,SHIFT=SHIFT,certify=certify,describe=describe,variant=variant)


def plan(root,rank=None):
    check(Path(m.__file__).resolve()==HERE/"mix27.py" and
          Path(__file__).resolve()==HERE/"sweep27.py","protocol import")
    for f,h in FROZEN.items():
        check(m.sha(HERE/f)==h,"protocol drift "+f)
    prev,frames=m.plan(root,rank)
    layouts={}
    pins=None
    for n,old in prev["layouts"].items():
        _,actual,layouts[n]=programs(old["C"])
        check(actual["C"]==prev["variants"]["C"] and layouts[n]["C"]==old["C"]
              and (pins is None or actual==pins),"compile or control mismatch")
        pins=actual
    cfg=dict(prev,stage="sweep27",mix27_pin=prev["pin"],variants=pins,
             arms=list(ARMS),order=[sequence(i) for i in range(m.N)],layouts=layouts,
             shift=SHIFT,tail_changed=False,holdout_complete=False)
    cfg["sources"].update({f:m.sha(HERE/f) for f in ("sweep27.py","sweep27_owner.sh")})
    cfg.pop("pin")
    cfg["pin"]=identity(cfg)
    return cfg,frames


bind=instantiate(m.bind,programs=programs)
preflight=instantiate(m.preflight,bind=bind,ARMS=ARMS)
measure=instantiate(m.measure,bind=bind,ARMS=ARMS,sequence=sequence)


class Session(g.Session):
    def __init__(self,root,rank):
        self.cfg,self.frames=plan(root,rank)
        self.passed=0

    execute=instantiate(g.Session.execute,preflight=preflight,measure=measure)


run=instantiate(g.run,Session=Session)
compare=instantiate(m.replay.comparison,sequence=sequence)
summarize=instantiate(m.summarize,ARMS=ARMS,sequence=sequence,compare=compare)
audit=instantiate(m.audit,ARMS=ARMS,plan=plan,summarize=summarize)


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
