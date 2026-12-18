"""Measure only native TP4 SUM and the cost of partitioning it. No model speed claim."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

import audit_tw
import tw_capture as source
import tw_partition as part
import tw_replay as base

PIN = "585212a1d2e51826134165288122644751fa0d0abd8868587fc115105be3cc2f"
HERE = Path(__file__).resolve().parent
WARM, TRIALS = 2, 12
check = source.check


def reference():
    file = HERE / "q38mix-twp01.json"
    check(source.sha(file)==PIN,"partition proof")
    frames = audit_tw.read(file)["frames"]
    check(all(f["confirmed"] and all(z["exact"] for z in f["trials"]) for f in frames),
          "original rejection not resolved")
    return {f["rows"]:f for f in frames}


def evaluate(x,y,reduce):
    import numpy as np
    import torch
    from torch import distributed as dist
    n = len(x)
    f = reference()[n]
    cut = f["trials"][0]["cut"]
    perm = part.rows(n,cut,f["boundaries"])
    device = "npu:"+str(dist.get_rank())
    index = torch.tensor(perm,device=device,dtype=torch.long)
    inverse = torch.tensor(np.argsort(perm).tolist(),device=device,dtype=torch.long)
    init = torch.from_numpy(x).view(torch.bfloat16).to(device)
    ref = torch.from_numpy(y).to(device)
    timings=[]
    def mark():
        e=torch.npu.Event(enable_timing=True)
        e.record()
        return e
    for i in range(WARM+TRIALS):
        for split in (bool(i%2),not bool(i%2)):
            value = init if split else init.clone()
            dist.barrier()
            torch.npu.synchronize()
            a=mark()
            if split:
                z=torch.index_select(value,0,index)
                b=mark()
                dist.all_reduce(z[:cut])
                dist.all_reduce(z[cut:])
                c=mark()
                result=torch.index_select(z,0,inverse)
            else:
                dist.all_reduce(value)
                result=value
            d=mark()
            d.synchronize()
            ms = [a.elapsed_time(b),b.elapsed_time(c),c.elapsed_time(d)] if split else [a.elapsed_time(d)]
            ok = bool((result.view(torch.int16)==ref).all().item())
            timings.append(dict(i=i,split=split,ms=ms,total=a.elapsed_time(d),ok=ok))
    return dict(script=source.sha(__file__),partition=PIN,cut=cut,timings=timings)


def metrics(series):
    check(len(series)==4,"rank set")
    expected = [(i,flag) for i in range(WARM+TRIALS) for flag in (bool(i%2),not bool(i%2))]
    for r in series:
        check([(e["i"],e["split"]) for e in r]==expected,"trial order")
        for e in r:
            check(e["ok"] is True and len(e["ms"])==(3 if e["split"] else 1)
                  and all(math.isfinite(x) and x>=0 for x in e["ms"]) and e["total"]>0
                  and abs(sum(e["ms"])-e["total"])<0.1,"timing or bits")
    a,b,p,h=[],[],[],[]
    for column in zip(*series):
        if column[0]["i"]<WARM:
            continue
        slow=max(e["total"] for e in column)
        if column[0]["split"]:
            b.append(slow)
            p.append(max(e["ms"][0]+e["ms"][2] for e in column))
            h.append(max(e["ms"][1] for e in column))
        else:
            a.append(slow)
    return dict(native_ms=median(a),two_serial_ms=median(b),gather_restore_ms=median(p),
                two_sum_ms=median(h),native_ab_ms=median(a[::2]),native_ba_ms=median(a[1::2]),
                serial_ab_ms=median(b[::2]),serial_ba_ms=median(b[1::2]))


def audit(root,out):
    plan=audit_tw.plan(root)
    check(audit_tw.read(out.parent/"exit_code")==0,"owner")
    controls=reference()
    reports=[]
    for rank in range(4):
        r=audit_tw.read(out/f"rank-{rank}.json")
        check((r["rank"],r["physical"],r["backend"])==(rank,rank+2,"hccl")
              and r["plan_sha"]==plan["plan_sha"] and r["audit"]==source.sha(audit_tw.__file__)
              and r["source"]==source.sha(base.__file__) and len(r["frames"])==2,"replay identity")
        reports.append(r)
    result=[]
    for j,f in enumerate(plan["frames"]):
        n=f["rows"]
        cut=controls[n]["trials"][0]["cut"]
        for role in source.ROLES:
            series=[]
            for r in reports:
                row=r["frames"][j]
                v=row[role]
                check((row["step"],row["rows"])==(f["step"],n) and v["cut"]==cut
                      and v["script"]==source.sha(__file__) and v["partition"]==PIN,"trial input")
                series.append(v["timings"])
            result.append(dict(step=f["step"],rows=n,role=role,cut=cut,**metrics(series)))
    return dict(diagnostic_only=True,plan_sha=plan["plan_sha"],warm=WARM,pairs=TRIALS,measurements=result,
                reports=[audit_tw.identity(r) for r in reports])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--plan-sha")
    a=p.parse_args()
    if a.plan_sha:
        base.evaluate=evaluate
        base.run(a.candidate,a.output,a.plan_sha)
    else:
        print(json.dumps(audit(a.candidate,a.output),sort_keys=True))
