"""TokenWeave/XY-Serve follow-up. Shorten both leading reductions.
C is join25.C. Cut 1 at 1152 rows, cut 2 at 3840 or 4224. Each logical
region keeps crossing rows in piece three. Preflight every BF16 field
before timing the full projection. The service and BA are unchanged.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import ModuleType

import mix27 as m
from mix27 import check,xy,j,screen,MERGE,edit,FRAMES,identity,HERE,instantiate

CUTS={"J":(1152,2688),"K":(1152,3072)}
ARMS=("C","J","K")


def sequence(i):
    return [dict(C="C",D="J",E="K")[a] for a in m.sequence(i)]


def describe(n,k,delta):
    if delta==0:
        return m.describe(n,k,0)
    check(n in {v[2] for v in FRAMES} and (k+delta,k-delta) in CUTS.values(),"unexpected cut")
    pieces=[k+delta,k-delta,n-2*k]
    check(all(v>0 for v in pieces) and all(v%384==0 for v in pieces[:2]),"width")
    inverse=[]
    spans=[]
    seen=[0,0,0]
    for i in range(12):
        count=(n*(i+1)+11)//12 - (n*i+11)//12
        sizes=[pieces[0]//12,pieces[1]//12,count-2*k//12]
        for a,w in enumerate(sizes):
            check(w>0,"empty zone")
            spans.append([a,seen[a],w])
            start=sum(pieces[:a])+seen[a]
            inverse.extend(range(start,start+w))
            seen[a]+=w
    check(seen==pieces and sorted(inverse)==list(range(n)),"coverage")
    return dict(pieces=pieces,logical=spans),inverse


certify=instantiate(m.certify,describe=describe)


def compile_variant(src,first,second,route):
    check((first,second) in CUTS.values(),"unscreened cut")
    # Keep k as half the combined height of the leading two segments.
    text=edit(src,"    rows = [r for offset in (0,m) for start in range(0,2*k,2*m)\n"
              "            for r in combined[start+offset:start+offset+m]]",
              f"""    if 2*k!={first+second}:
        raise ValueError("cut drift")
    rows = [r for lo,hi in ((0,{first//12}),({first//12},2*m)) for start in range(0,2*k,2*m)
            for r in combined[start+lo:start+hi]]""")
    text=edit(text,"(cut,cut,n-2*cut)",f"({first},{second},n-2*cut)")
    text=edit(text,"(idx[:k], idx[k:2*k], idx[2*k:])",
              f"(idx[:{first}],idx[{first}:2*k],idx[2*k:])")
    flow=ModuleType("front28_"+str(second))
    vars(flow).update(route=route,scatter=screen.scatter)
    exec(compile(text,"<front28>","exec"),vars(flow))
    check(flow.reference is xy.base.control and flow.RESTORE=="select","parent")
    return flow,sha256(text.encode()).hexdigest()


def programs(base):
    parent,pins,route=j.programs(base)
    ctrl=parent["C"]
    raw=Path(parent["A"].__file__).read_bytes()
    check(sha256(raw).hexdigest()==xy.LEAN,"parent")
    anchor='            if packed_out and key == "res2":'
    src=edit(raw.decode(),anchor,MERGE+anchor)
    check(sha256(src.encode()).hexdigest()==pins["C"],"control source")
    n,k=base["rows_examined"],base["k"]
    rows,_=ctrl.permutations(n,k)
    flows={"C":ctrl}
    versions={"C":pins["C"]}
    cuts={"C":m.certify(ctrl,base,rows,0)}
    check(cuts["C"]["logical"]==route["logical"],"control")
    for key,(a,b) in CUTS.items():
        mid=(a+b)//2
        expected,_=describe(n,mid,a-mid)
        flows[key],versions[key]=compile_variant(src,a,b,expected)
        reordered,_=ctrl.permutations(n,mid)
        cuts[key]=certify(flows[key],dict(base,k=mid),reordered,a-mid)
    check(len(set(versions.values()))==3 and len({c["order_sha256"] for c in cuts.values()})==3,
          "inactive variant")
    return flows,versions,cuts


def plan(root,rank=None):
    check(m.sha(HERE/"mix27.py")=="dce957fb4cd58a34a1266dbb67606e0d66980df0b68b765f0140fda2eb54f279",
          "parent drift")
    prev,frames=m.plan(root,rank)
    layouts={}
    for n,old in prev["layouts"].items():
        _,pins,layouts[n]=programs(old["C"])
        check(pins["C"]==prev["variants"]["C"] and layouts[n]["C"]==old["C"],"control drift")
    cfg=dict(prev,stage="front28",mix27_pin=prev["pin"],variants=pins,
             arms=list(ARMS),order=[sequence(i) for i in range(m.N)],layouts=layouts,
             tail_changed=True)
    for k in ("pin","shift"):
        cfg.pop(k)
    cfg["sources"].update({f:m.sha(HERE/f) for f in ("front28.py","front28_owner.sh")})
    cfg["pin"]=identity(cfg)
    return cfg,frames


bind=instantiate(m.bind,programs=programs)
preflight=instantiate(m.preflight,bind=bind,ARMS=ARMS)
measure=instantiate(m.measure,bind=bind,ARMS=ARMS,sequence=sequence)


class Session(m.g.Session):
    def __init__(self,root,rank):
        self.cfg,self.frames=plan(root,rank)
        self.passed=0

    execute=instantiate(m.g.Session.execute,preflight=preflight,measure=measure)


run=instantiate(m.g.run,Session=Session)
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
