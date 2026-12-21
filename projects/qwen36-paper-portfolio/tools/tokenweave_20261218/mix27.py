"""XY-Serve §5.3 shape screen on the TokenWeave/ALT projection.

Move 32 rows per zone between two equal interior pieces, keeping the
last piece and both logical XY merges fixed. C is frozen join25.C.
Preflight the same eleven BF16 tensors as hyper24 before any paired burst.
No new kernel, attention, VTC, BA or service execution. Run via MAIN only.
"""
import argparse
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import time
from types import ModuleType, SimpleNamespace

import gatecost26 as g
from gatecost26 import (j,screen,xy,replay,runner,check,sha,identity,HERE,
                        BURST,FIELDS,FRAMES,N,WARM,instantiate)
from overlap26 import MERGE, edit

SHIFT={"C":0,"D":-384,"E":384}
ARMS=tuple(SHIFT)
ORDERS=list(permutations(ARMS))


def sequence(i):
    return list(ORDERS[(i-WARM)%len(ORDERS)])


def variant(raw,delta,route):
    # k always means half the combined height of the first two pieces.
    check(delta in (-384,384),"unscreened displacement")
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
    ns=ModuleType("mix27_"+str(delta))
    vars(ns).update(route=route,scatter=screen.scatter)
    exec(compile(src,"<mix27.compute>","exec"),vars(ns))
    check(ns.RESTORE=="select" and ns.reference is xy.base.control,"binding")
    return ns,sha256(src.encode()).hexdigest()


def describe(n,k,delta):
    check(n in {v[2] for v in FRAMES} and k==xy.tri21_flow.width(n)
          and delta in SHIFT.values(),"unknown cut or frame")
    pieces=[k+delta,k-delta,n-2*k]
    check(min(pieces)>=1536 and all(not x%384 for x in pieces[:2]),"piece width")
    # Independent selector inverse derived from the twelve logical boundaries.
    spans=[]
    offsets=[0,0,0]
    inverse=[]
    for zone in range(12):
        count=(n*(zone+1)+11)//12 - (n*zone+11)//12
        sizes=[pieces[0]//12,pieces[1]//12,count-2*k//12]
        check(min(sizes)>0,"empty run")
        for i,size in enumerate(sizes):
            start=sum(pieces[:i])+offsets[i]
            inverse.extend(range(start,start+size))
            spans.append([i,offsets[i],size])
            offsets[i]+=size
    check(offsets==pieces and sorted(inverse)==list(range(n)),"restore coverage")
    return dict(pieces=pieces,logical=spans),inverse


def certify(flow,base,rows0,delta):
    n,k=base["rows_examined"],base["k"]
    route,inverse=describe(n,k,delta)
    rows,inv=flow.permutations(n,k)
    check(inv==inverse and [rows[i] for i in inv]==list(range(n)) and
          rows[2*k:]==rows0[2*k:],"logical order or tail")
    start=cross=0
    full=xy.tri_tree22.boundaries(n)
    for count in route["pieces"]:
        local=xy.tri_tree22.boundaries(count)
        for i,row in enumerate(rows[start:start+count]):
            zone=xy.tri_tree22.signature(row,full)
            check(zone==xy.tri_tree22.signature(i,local),"K64 row mismatch")
            cross+=zone[1]!=5120
        start+=count
    check(start==n and cross==base["crossing_rows"],"crossing count")
    return dict(route,rows_examined=n,k=k,order_sha256=identity([rows,inv]),
                crossing_rows=cross,mismatches=0,delta=delta)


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
    cuts={"C":certify(ctrl,base,rows,0)}
    check(cuts["C"]["logical"]==route["logical"] and
          cuts["C"]["order_sha256"]==base["order_sha256"],"control layout")
    for arm in ARMS[1:]:
        data,_=describe(n,k,SHIFT[arm])
        flows[arm],versions[arm]=variant(src,SHIFT[arm],data)
        cuts[arm]=certify(flows[arm],base,rows,SHIFT[arm])
    check(len(set(versions.values()))==3 and
          len({c["order_sha256"] for c in cuts.values()})==3,"inactive displacement")
    return flows,versions,cuts


def plan(root,rank=None):
    prev,frames=g.plan(root,rank)
    check(Path(edit.__code__.co_filename).resolve()==HERE/"overlap26.py" and
          Path(__file__).resolve()==HERE/"mix27.py","protocol import")
    layouts={}
    pins=None
    for n,base in prev["layouts"].items():
        _,actual,layouts[n]=programs(base)
        check(actual["C"]==prev["parent_core_sha256"] and
              (pins is None or actual==pins),"compile or control mismatch")
        pins=actual
    cfg=dict(prev,stage="mix27",gatecost_pin=prev["pin"],variants=pins,
             arms=list(ARMS),order=[sequence(i) for i in range(N)],layouts=layouts,
             reference="sealed_11_fields",control_arm="C",shift=SHIFT,
             logical_merge=["q","norm2"],tail_changed=False,
             conditional_on_k64=True,threshold_both_clocks_ms=screen.MIN_MS,
             gate=dict(wins=7,positive_median_by_order=True,no_regular_peak_growth=True))
    for key in ("pin","observed_arm","targets_ms"):
        cfg.pop(key)
    cfg["sources"].update({f:sha(HERE/f) for f in ("overlap26.py","mix27.py","mix27_owner.sh")})
    cfg["pin"]=identity(cfg)
    return cfg,frames


def bind(t,dist,d,stream,norm):
    base=xy.layout(xy.deployed(),len(d["x"]))["A"]
    flows,pins,cuts=programs(base)
    check(tuple(d["wup"].shape)==g.DIMS["gate_up"] and tuple(d["wd"].shape)==g.DIMS["down"]
          and d["wup"].dtype==d["wd"].dtype==t.bfloat16,"invalid FFN dimensions")
    def ar(y):
        dist.all_reduce(y)
        return y
    def accept(bad):
        x=t.tensor([int(not bad)],dtype=t.int32,device=d["x"].device)
        return int(ar(x).item())==4
    entries={}
    for arm,flow in flows.items():
        cut=cuts[arm]
        k=cut["k"]
        order=flow.indices(t,d["x"].device,len(d["x"]),k)
        idx,inv=order
        check(identity([idx.cpu().tolist(),inv.cpu().tolist()])==cut["order_sha256"],
              "device selector drift")
        first=cut["pieces"][0]
        t.npu.synchronize()
        try:
            with t.npu.stream(stream):
                chunks=tuple(t.index_select(d["res"],0,x) for x in
                             (idx[:first],idx[first:2*k],idx[2*k:]))
        finally:
            t.npu.synchronize()
        edge=flow.ResidualPieces(chunks,stream,order,k)
        state=dict(d,res=edge,packed_in=True,packed_out=True)
        entries[arm]=(state,ar,norm,order,k,stream)
    return flows,pins,cuts,entries,accept


def trace(t,flow,args,d,cut):
    """Trace the actual residual consumers and O/MLP/Q/six HCCL launches."""
    state,ar,norm,order,k,stream=args
    fields={key:[] for key in replay.ALL_FIELDS if key not in FIELDS}
    calls=[]
    def linear(x,w):
        key=next(v for v in ("wo","wup","wd","wq") if w is d[v])
        calls.append([key,len(x)])
        y=t.nn.functional.linear(x,w)
        if key!="wq":
            fields[{"wo":"o","wup":"up","wd":"down"}[key]].append(y)
        return y
    def act(x):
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
    proxy=replay.Proxy(t,nn=SimpleNamespace(functional=SimpleNamespace(linear=linear)),
                       ops=SimpleNamespace(npu=SimpleNamespace(npu_swiglu=act)))
    out=flow.compute(proxy,state,checked_ar,checked_norm,order,k,stream)
    t.npu.synchronize()
    check(calls==schedule(cut),"launch sequence")
    ref=replay.logical(t,flow,args,out)
    for key,parts in fields.items():
        check([len(p) for p in parts]==cut["pieces"],"trace pieces "+key)
        ref[key]=t.index_select(t.cat(parts),0,order[1])
    bad=runner.failed(t,ref,d,replay.ALL_FIELDS)
    t.npu.synchronize()
    return bad,calls


def schedule(cut):
    return [[op,m] for group in (("wo","ar"),("wup","wd","ar"),("wq",))
            for m in cut["pieces"] for op in group]


def preflight(t,dist,d,stream,norm):
    flows,pins,cuts,entries,accept=bind(t,dist,d,stream,norm)
    rec=dict(phase="untimed_validation",layout=cuts,variants=pins,full={},calls={},trace={},samples=[])
    for arm in ARMS:
        bad,calls=trace(t,flows[arm],entries[arm],d,cuts[arm])
        rec["full"][arm]=bad
        rec["calls"][arm]=calls
        if not accept(bad):
            return rec
    rec["complete"]=True
    return rec


def measure(t,dist,d,stream,norm):
    flows,pins,cuts,entries,accept=bind(t,dist,d,stream,norm)
    rec=dict(phase="paired",layout=cuts,variants=pins,trace={},samples=[])
    for i in range(-1,N):
        retain=i<0
        order=list(ARMS) if retain else sequence(i)
        vals=rec["trace"] if retain else {}
        if not retain:
            rec["samples"].append(dict(order=order,values=vals))
        for arm in order:
            flow,args=flows[arm],entries[arm]
            def call():
                return flow.compute(t,*args)
            dist.barrier()
            t.npu.synchronize()
            t.npu.reset_peak_memory_stats()
            initial=t.npu.memory_allocated()
            start=time.perf_counter_ns()
            saved,elapsed=screen.base.burst(t,call,2,retain)
            wall=(time.perf_counter_ns()-start)*1e-6
            peak=t.npu.max_memory_allocated()-initial
            bad=[runner.failed(t,replay.logical(t,flow,args,x),d,FIELDS) for x in saved]
            del saved
            vals[arm]=dict(base=initial,peak=peak,burst_ms=elapsed,wall_ms=wall,failed=bad)
            if not accept(any(bad)):
                return rec
    rec["complete"]=True
    return rec


class Session(g.Session):
    def __init__(self,root,rank):
        self.cfg,self.frames=plan(root,rank)
        self.passed=0

    execute=instantiate(g.Session.execute,preflight=preflight,measure=measure)


run=instantiate(g.run,Session=Session)
compare=instantiate(replay.comparison,sequence=sequence)


def summarize(cfg,geom,workers):
    step,layer,n=geom
    cuts=cfg["layouts"][str(n)]
    check(len(workers)==4,"rank coverage")
    for w in workers:
        check(w.get("complete") is True and w["phase"]=="paired" and
              (w["step"],w["layer"],w["rows"])==geom and w["layout"]==cuts and
              w["variants"]==cfg["variants"] and len(w["samples"])==N,
              "frame binding")
        for i,row in enumerate([dict(order=list(ARMS),values=w["trace"])]+w["samples"],-1):
            check(row["order"]==(list(ARMS) if i<0 else sequence(i)) and set(row["values"])==set(ARMS),
                  "paired order")
            for x in row["values"].values():
                screen.valid(x,BURST if i<0 else 1)
    pairs={key+"_vs_C":compare(workers,"C",key) for key in ARMS[1:]}
    return dict(step=step,layer=layer,rows=n,pairs=pairs,
                clear={key:j.worth(pairs[key+"_vs_C"]) for key in ARMS[1:]})


def audit(root,out,pin):
    cfg,_=plan(root)
    check(cfg["pin"]==pin,"plan changed")
    runner.tw_inputs.private(out)
    check((out.parent/"exit_code").read_text().strip()=="0","owner exit")
    paths=[out/f"rank-{i}.json" for i in range(4)]
    check(set(out.iterdir())==set(paths) and all(p.is_file() and not p.is_symlink() for p in paths),
          "output files")
    reports=[xy.read(p) for p in paths]
    for rank,r in enumerate(reports):
        check((r["rank"],r["physical"])==(rank,rank+2) and r["config"]==cfg and
              len(r["frames"])==2*len(FRAMES),"rank or source mismatch")
        for (step,layer,n),rec in zip(FRAMES,r["frames"]):
            layout=cfg["layouts"][str(n)]
            expected=dict(step=step,layer=layer,rows=n,phase="untimed_validation",trace={},samples=[],
                          calls={a:schedule(layout[a]) for a in ARMS},
                          complete=True,full={a:[] for a in ARMS},layout=layout,variants=cfg["variants"])
            check(rec==expected,"missing or rejected numerical preflight")
    rows=[summarize(cfg,geom,[r["frames"][i+len(FRAMES)] for r in reports]) for i,geom in enumerate(FRAMES)]
    count=len(rows)*4*len(ARMS)
    full=count*len(replay.ALL_FIELDS)
    retained=count*len(FIELDS)*BURST
    tails=count*len(FIELDS)*N
    return dict(config=cfg,ranks_sha256=[sha(p) for p in paths],frames=rows,
                preflight_bf16_checks=full,retained_bf16_checks=retained,
                timed_tail_bf16_checks=tails,exact_chain_checks=full+retained+tails,
                eligible_for_holdout={a:all(r["clear"][a] for r in rows) for a in ARMS[1:]},
                holdout_complete=False,q64_measured=False,formal=False,
                model_claim=False,online_policy_changed=False)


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
