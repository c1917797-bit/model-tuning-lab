"""Fold adjacent GateUp M rows on the frozen three-piece TokenWeave chain.

XY-Serve §5.3 motivates testing effective GEMM heights. This adaptation
uses the native BF16 linear operator, not a new tile kernel. Compare C with
H (0+1) and I (1+2). The extra main-stream wait, cat and result lifetimes
are inside the full timed projection. No BA execution or serving.
"""
import argparse
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace

import mix27 as m
from mix27 import check,xy,j,g,screen,HERE,FRAMES,instantiate,identity,edit

FOLD={"C":None,"H":0,"I":1}
ARMS=tuple(FOLD)
ORDERS=list(permutations(ARMS))
FROZEN={"mix27.py":"dce957fb4cd58a34a1266dbb67606e0d66980df0b68b765f0140fda2eb54f279",
        "mix27_owner.sh":"bb235f426718ba6f1e7d141127563b75f58bc329a76667c56c6dd115f3cc6964"}


def sequence(i):
    return list(ORDERS[(i-m.WARM)%len(ORDERS)])


def fold_source(src,start):
    check(start in (0,1),"non-adjacent fold")
    # acquire waits for that slice's AR1/AddNorm1 event and releases the O
    # producer. Acquire each slice exactly once. Enqueue(2) still fences the
    # first normalization's storage on the communication stream after Down.
    # Both slices are views, so the shared allocation survives the first Down.
    old='''            h = acquire(i)
            mark(f"mlp.{i}.start")
            up = linear(h["value"], d["wup"])'''
    new='''            if i == SECOND:
                h = neighbor
                del neighbor
            else:
                h = acquire(i)
            mark(f"mlp.{i}.start")
            if i == FIRST:
                neighbor = acquire(i+1)
                joined = t.cat((h["value"], neighbor["value"]))
                joint_up = linear(joined, d["wup"])
                del joined
                up = joint_up[:k]
            elif i == SECOND:
                up = joint_up[k:]
                del joint_up
            else:
                up = linear(h["value"], d["wup"])'''
    return edit(src,old,new.replace("FIRST",str(start)).replace("SECOND",str(start+1)))


def programs(base):
    parent,pins,route=j.programs(base)
    ctrl=parent["C"]
    raw=Path(parent["A"].__file__).read_bytes()
    check(sha256(raw).hexdigest()==xy.LEAN,"parent")
    anchor='            if packed_out and key == "res2":'
    src=edit(raw.decode(),anchor,m.MERGE+anchor)
    check(sha256(src.encode()).hexdigest()==pins["C"],"control source")
    n,k=base["rows_examined"],base["k"]
    rows,_=ctrl.permutations(n,k)
    c=m.certify(ctrl,base,rows,0)
    check(c["logical"]==route["logical"] and c["order_sha256"]==base["order_sha256"]
          and c["pieces"]==[k,k,n-2*k],"control layout")
    flows={"C":ctrl}
    versions={"C":pins["C"]}
    cuts={"C":c}
    for arm in ARMS[1:]:
        start=FOLD[arm]
        code=fold_source(src,start)
        flow=ModuleType("fold27_"+arm)
        vars(flow).update(route=route,scatter=screen.scatter)
        exec(compile(code,"<fold27."+arm+">","exec"),vars(flow))
        check(flow.RESTORE=="select" and flow.reference is xy.base.control
              and m.certify(flow,base,rows,0)==c,"binding or layout drift")
        cuts[arm]=dict(c,fold=start)
        flows[arm]=flow
        versions[arm]=sha256(code.encode()).hexdigest()
    check(len(set(versions.values()))==3,"inactive fold")
    return flows,versions,cuts


def schedule(cut):
    p=cut["pieces"]
    start=cut.get("fold")
    if start is None:
        return m.schedule(cut)
    check(start in (0,1),"bad fold")
    ops=[[op,n] for n in p for op in ("wo","ar")]
    for i,n in enumerate(p):
        if i==start:
            ops.extend([[op,n+p[i+1]] for op in ("join","wup")])
        elif i!=start+1:
            ops.append(["wup",n])
        ops.extend([["wd",n],["ar",n]])
    return ops+[["wq",n] for n in p]


def plan(root,rank=None):
    check(Path(m.__file__).resolve()==HERE/"mix27.py" and
          Path(__file__).resolve()==HERE/"fold27.py","protocol import")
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
    cfg=dict(prev,stage="fold27",mix27_pin=prev["pin"],variants=pins,
             arms=list(ARMS),order=[sequence(i) for i in range(m.N)],layouts=layouts,
             fold_start=FOLD,fold_axis="gate_up_M",timed_cat_and_wait=True,
             launch_order={n:{a:schedule(x) for a,x in lays.items()} for n,lays in layouts.items()},
             holdout_complete=False)
    cfg["sources"].update({f:m.sha(HERE/f) for f in ("fold27.py","fold27_owner.sh")})
    for key in ("pin","shift"):
        cfg.pop(key)
    cfg["pin"]=identity(cfg)
    return cfg,frames


def trace(t,flow,args,d,cut):
    """Witness the actual joined inputs and compare all 11 logical fields."""
    state,ar,norm,order,k,stream=args
    fields={key:[] for key in m.replay.ALL_FIELDS if key not in m.FIELDS}
    calls=[]
    start=cut.get("fold")
    joined=[]
    def cat(parts,*args,**kw):
        y=t.cat(parts,*args,**kw)
        if len(parts)==2:
            check(start in (0,1) and not joined and y.is_contiguous()
                  and all(x is fields["norm1"][start+i] for i,x in enumerate(parts)),
                  "joined norm1 order")
            joined.append(y)
            calls.append(["join",len(y)])
        return y
    def linear(x,w):
        key=next(v for v in ("wo","wup","wd","wq") if w is d[v])
        if key=="wup" and start is not None and len(fields["up"])==start:
            check(len(joined)==1 and x is joined[0],"joined input")
        calls.append([key,len(x)])
        y=t.nn.functional.linear(x,w)
        if key!="wq":
            fields[{"wo":"o","wup":"up","wd":"down"}[key]].append(y)
        return y
    def act(x):
        check(len(x)==cut["pieces"][len(fields["act"])],"activation height")
        y=t.ops.npu.npu_swiglu(x)
        fields["act"].append(y)
        return y
    def checked_ar(x):
        y=ar(x.clone())
        calls.append(["ar",len(y)])
        fields["ar1" if len(fields["ar1"])<3 else "ar2"].append(y)
        return y
    def checked_norm(y,r,w):
        if w is d["w1"]:
            check(r is state["res"].chunks[len(fields["norm1"])],"residual alias")
        z,v=norm(y,r,w)
        if w is d["w1"]:
            fields["norm1"].append(z)
            fields["res1"].append(v)
        return z,v
    proxy=m.replay.Proxy(t,cat=cat,nn=SimpleNamespace(functional=SimpleNamespace(linear=linear)),
                         ops=SimpleNamespace(npu=SimpleNamespace(npu_swiglu=act)))
    out=flow.compute(proxy,state,checked_ar,checked_norm,order,k,stream)
    t.npu.synchronize()
    check(calls==schedule(cut),"launch sequence")
    ref=m.replay.logical(t,flow,args,out)
    for key,parts in fields.items():
        sizes=[n for op,n in calls if op=="wup"] if key=="up" else cut["pieces"]
        check([len(p) for p in parts]==sizes,"trace pieces "+key)
        ref[key]=t.index_select(t.cat(parts),0,order[1])
    bad=m.runner.failed(t,ref,d,m.replay.ALL_FIELDS)
    t.npu.synchronize()
    return bad,calls


bind=instantiate(m.bind,programs=programs)
preflight=instantiate(m.preflight,bind=bind,ARMS=ARMS,trace=trace)
measure=instantiate(m.measure,bind=bind,ARMS=ARMS,sequence=sequence)


class Session(g.Session):
    def __init__(self,root,rank):
        self.cfg,self.frames=plan(root,rank)
        self.passed=0

    execute=instantiate(g.Session.execute,preflight=preflight,measure=measure)


run=instantiate(g.run,Session=Session)
compare=instantiate(m.replay.comparison,sequence=sequence)
summarize=instantiate(m.summarize,ARMS=ARMS,sequence=sequence,compare=compare)
audit=instantiate(m.audit,ARMS=ARMS,plan=plan,schedule=schedule,summarize=summarize)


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
