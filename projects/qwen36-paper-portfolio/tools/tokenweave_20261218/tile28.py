"""ALT-inspired GateUp storage only, using the original TokenWeave stream DAG.
Compare normal BF16 linear with a static K-major backing (T) or NZ (Z).
No weight copy in a timed call. Both weights coexist for paired screening.
"""
import argparse
import json
import os
from pathlib import Path
import mix27 as m
from mix27 import check,instantiate,HERE,identity

MODE=os.environ.get("Q38_TILE28","T")
check(MODE in ("T","Z"),"unknown mode")
ARMS=("C",MODE)
SOURCES={"mix27.py":"dce957fb4cd58a34a1266dbb67606e0d66980df0b68b765f0140fda2eb54f279",
         "mix27_owner.sh":"bb235f426718ba6f1e7d141127563b75f58bc329a76667c56c6dd115f3cc6964"}


def sequence(i):
    return list(ARMS if i%2==0 else ARMS[::-1])


def description(layout):
    return dict(shape=[8704,5120],kind=layout,prepared_once=True,extra_weight_bytes=8704*5120*2)


def programs(base):
    parent,pins,layouts=m.programs(base)
    ctrl=parent["C"]
    # Preserve the identical compute function. The variant identity includes
    # the exact packing code and the selected storage, validated on device.
    variants={"C":pins["C"],MODE:identity([pins["C"],m.sha(HERE/"tile28.py"),description(MODE)])}
    cuts={a:dict(layouts["C"],weight=description(a)) for a in ARMS}
    return {a:ctrl for a in ARMS},variants,cuts


def plan(root,rank=None):
    check(Path(m.__file__).resolve()==HERE/"mix27.py","wrong parent")
    for f,h in SOURCES.items():
        check(m.sha(HERE/f)==h,"source drift "+f)
    prev,frames=m.plan(root,rank)
    layouts={}
    for n,old in prev["layouts"].items():
        _,pins,layouts[n]=programs(old["C"])
        check(pins["C"]==prev["variants"]["C"] and layouts[n]["C"]["pieces"]==old["C"]["pieces"],
              "C differs")
    cfg=dict(prev,stage="tile28",mix27_pin=prev["pin"],variants=pins,
             arms=list(ARMS),order=[sequence(i) for i in range(m.N)],layouts=layouts,
             setup_outside_burst=True,paired_residency=True,format_variant=MODE)
    for k in ("pin","shift"):
        cfg.pop(k)
    cfg["sources"].update({f:m.sha(HERE/f) for f in ("tile28.py","tile28_owner.sh")})
    cfg["pin"]=identity(cfg)
    return cfg,frames


_original=instantiate(m.bind,programs=programs)


def packed(t,w,mode):
    check(tuple(w.shape)==(8704,5120) and w.dtype==t.bfloat16 and w.is_contiguous(),"source shape")
    if mode=="T":
        p=w.t().contiguous().t()
        check(tuple(p.stride())==(1,8704) and not p.is_contiguous(),"transpose materialization")
    elif mode=="Z":
        import torch_npu as npu
        check(npu.get_npu_format(w)!=29,"source already NZ")
        p=npu.npu_format_cast(w,29)
        check(npu.get_npu_format(p)==29,"NZ not active")
    else:
        raise ValueError("unapproved pack")
    check(w.data_ptr()!=p.data_ptr() and w.shape==p.shape and w.dtype==p.dtype and w.device==p.device,
          "weight identity")
    # Compare BF16 bits after a round trip, including signed zeros.
    restored=npu.npu_format_cast(p,2) if mode=="Z" else p.contiguous()
    check(t.equal(w.view(t.int16),restored.view(t.int16)),"weight drift")
    return p


def bind(t,dist,d,stream,norm):
    flows,pins,cuts,entries,accept=_original(t,dist,d,stream,norm)
    state=entries[MODE][0]
    state["wup"]=packed(t,d["wup"],MODE)
    check(entries["C"][0]["wup"] is d["wup"],"control alias")
    t.npu.synchronize()
    return flows,pins,cuts,entries,accept


def trace(t,flow,args,d,cut):
    w=args[0]["wup"]
    check((w is d["wup"])==(cut["weight"]["kind"]=="C"),"packing bypass")
    # m.trace checks identity on each real linear and its order, including
    # all three GateUp calls, before rebuilding all 11 logical fields.
    return m.trace(t,flow,args,dict(d,wup=w),cut)


preflight=instantiate(m.preflight,bind=bind,ARMS=ARMS,trace=trace)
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
