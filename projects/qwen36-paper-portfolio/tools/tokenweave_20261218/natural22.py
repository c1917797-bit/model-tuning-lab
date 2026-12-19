"""Shadow one free Q64 observation with independent generation by the other arm.

A diagnostic. The API window sees only 34 input digests in first-seen worker
order. No token, placement after admission, output, or winner is injected.
Even a successful replay is NOT a pair of free launches or a performance run.
"""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import re

import first22 as free
import tw_wave
import audit_wave as ordered
import audit_wave_depth as depth
import wave_entry
from wave_depth_entry import private, base, TW, CONTROL
from q64_audit import check, digest, read

HERE=Path(__file__).resolve().parent
PINS={"first22.py":"6c6092192a9e18ea58baca303d7c50e17dce6cadf69fb80a58f00eea066cab51",
      **wave_entry.PINS,**CONTROL}


def sequence(layout,keys):
    keys=list(keys)
    seen=list(dict.fromkeys(row[0] for frame in layout for row in frame))
    check(len(seen)==len(keys)==34 and seen[:2]==keys[:2] and set(seen)==set(keys)
          and all(re.fullmatch("[0-9a-f]{64}",k) for k in seen),"natural membership")
    return seen


def render(keys):
    """Reuse the original bounded window. Only the sort key changes."""
    path=HERE/"tw_wave.py"
    check(digest(path)==PINS[path.name],"window drift")
    src=path.read_text()
    spec="ordered = sorted(enumerate(tickets),key=lambda p:p[1][1])"
    check(src.count(spec)==1 and src.count("WAIT_MS = 750")==1,"sort site")
    code=src.replace("No response, historical ordering, scheduler mutation or artificial prompt keys.",
        "Native scheduler, API sorted by a prior first-appearance order. Diagnostic only.")
    code=code.replace("WAIT_MS = 750","WAIT_MS = 750\nPRIOR22 = "+repr(dict(zip(keys,range(34)))))
    code=code.replace(spec,spec.replace(":p[1][1]",":PRIOR22[p[1][1]]"))
    compile(code,"<tw_wave.natural22>","exec")
    return code.encode()


class Site(free.Sources):
    def __init__(self,folder,body):
        super().__init__(folder)
        self.window=body

    def __truediv__(self,key):
        if key=="tw_wave.py":
            return SimpleNamespace(read_bytes=lambda:self.window)
        return super().__truediv__(key)


def spec(role,length):
    v=free.spec(role,length)
    v["plugins"].insert(1,dict(key="q38_wave",module="tw_wave",files=["tw_wave.py"],
                              env={"Q38_WAVE":"$TRACE"}))
    return v


def expected(ctx,root,role,port):
    artifact={k:ctx.variant_pins[k] for k in TW}
    artifact["tw_wave.py"]=ctx.binding["window"]
    plan,files=private(base.expected,spec=spec,SOURCES=artifact,__file__=__file__)(ctx,root,role,port)
    pins={"tw_wave.py":artifact["tw_wave.py"],"tw_capture.py":artifact["tw_capture.py"],
          "tw_observe.py":free.RENDER}
    if role=="Bobs":
        pins.update(artifact)
    check(plan["plugin_hashes"]==pins and role==ctx.binding["replay_role"],"replay plugins")
    plan.update(first_probe=free.PROBE,free_admission=False,natural_replay=ctx.binding,
                prior_boundary=ctx.proof)
    return plan,files


run=private(base.run,expected=expected)


def validation(keys):
    """Transform actual API digest keys to ordinal sort keys for legacy validation.
    Core records and API request ids are independently joined by the verifier.
    """
    lookup=dict(zip(keys,range(34)))
    def validate(api,core,cases,length):
        translated=[dict(x,key=lookup[x["key"]]) for x in api]
        a,d,info=ordered.validate(translated,core,{lookup[k]:v for k,v in cases.items()},length)
        check(d==list(range(2,34)) and info["complete_single_wave"],"dispatch order or cohort")
        return [keys[i] for i in a],[keys[i] for i in d],info
    return validate


def inspect(ctx,owner,keys):
    role=ctx.binding["replay_role"]
    def workers(root,pins,hits,mode):
        check(mode=="measure" and set(pins)==set(TW)|{"tw_observe.py","tw_wave.py"} and
              all(pins[k]==ctx.variant_pins[k] for k in TW),"TW source")
        return depth.implementation(ctx).inspect_workers(root,{k:pins[k] for k in TW},hits,mode)
    svc=SimpleNamespace(inspect_workers=workers,closed=free.obs.svc.closed)
    entry=SimpleNamespace(q64=base.q64,expected=expected,VARIANT=free.wave.MANIFEST)
    read_arm=private(free.obs.arm,entry=entry,svc=svc)
    ordered_arm=private(ordered.audit,read_arm=read_arm,validate=validation(keys))
    out=private(depth.audit,entry=entry,bind_arm=lambda ctx:ordered_arm)(ctx,owner,role)
    detail=free.first.audit(owner/role,out)
    return out,detail


def align(a,b):
    v=free.obs.comparison(a,b,True)
    fields=("step","slot","offset","width","rows","mixed","role","draft","accepted","start","length")
    def count(left,right):
        check(len(left)==len(right)==512,"sampler length")
        return [sum(getattr(u,k)==getattr(w,k) for u,w in zip(left,right)) for k in fields]
    totals=[count(x,y) for x,y in zip(a["events"],b["events"])]
    check(len(totals)==34,"event coverage")
    return dict(http=v,same_layout=a["layout"]==b["layout"],
                warm_matches=dict(zip(fields,map(sum,zip(*totals[:2])))),
                measured_matches=dict(zip(fields,map(sum,zip(*totals[2:])))))


def gates(d):
    m=d["alignment"]
    counts=d["initial"]["counts"]
    return dict(coverage=not d["uncovered_rows"],layout=m["same_layout"],
                output=m["http"]["warm_exact"]==2 and m["http"]["measured_exact"]==32,
                events=all(v==n for k,n in (("warm_matches",1024),("measured_matches",16384))
                           for v in m[k].values()),
                first_hidden=counts["same_hidden"]==32,first_logits=counts["same_logits"]==32)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run","audit"))
    for name in ("helpers","frozen","source","owner"):
        parser.add_argument("--"+name,type=Path,required=name!="owner")
    parser.add_argument("--free-role",choices=("Aobs","Bobs"),required=True)
    opt=parser.parse_args()
    check(bool(opt.owner)==(opt.action=="audit"),"owner")
    for f,h in PINS.items():
        check(digest(HERE/f)==h,"helper drift "+f)
    ctx=free.setup(opt.helpers.resolve(strict=True),opt.frozen.resolve(strict=True))
    sender=opt.free_role
    target="Aobs" if sender=="Bobs" else "Bobs"
    source=opt.source.resolve(strict=True)
    natural=free.inspect(ctx,source,sender)
    arm=natural[0]
    keys=sequence(arm["layout"],map(tw_wave.content,ctx.prompts))
    body=render(keys)
    ctx.binding=dict(free_role=sender,replay_role=target,source=source.name,
                  source_plan=arm["summary"]["plan_sha256"],layout=arm["summary"]["layout_sha256"],
                  window=hashlib.sha256(body).hexdigest(),
                  order_sha256=hashlib.sha256("".join(keys).encode()).hexdigest())
    ctx.mp=SimpleNamespace(stage=private(ctx.mp.stage,HERE=Site(ctx.variant,body)))
    if opt.action=="run":
        run(ctx,target)
        return
    report=dict(binding=ctx.binding,ordered_api_only=True,free_pair=False,
                formal=False,numerical_gate_passed=False,role_order=["Aobs","Bobs"])
    if opt.action=="plan":
        plan,_=expected(ctx,Path("/plan")/target,target,1)
        report.update(plan_only=True,plugins=plan["plugin_hashes"],env=plan["plugin_env"],
                      launcher=plan["launcher_sha"])
    else:
        replay=inspect(ctx,opt.owner.resolve(strict=True),keys)
        (a,x),(b,y)=(replay,natural) if target=="Aobs" else (natural,replay)
        missing=sorted(set(b["summary"]["geometry"]["eligible_rows"])-set(ctx.proof["selected_rows"]))
        report.update(Aobs=a["summary"],Bobs=b["summary"],alignment=align(a,b),
                      initial=free.first.compare(x,y),uncovered_rows=missing)
        report["gates"]=gates(report)
    print(json.dumps(report,sort_keys=True,allow_nan=False))
    if "gates" in report and not all(report["gates"].values()):
        raise SystemExit(2)


if __name__=="__main__":
    main()
