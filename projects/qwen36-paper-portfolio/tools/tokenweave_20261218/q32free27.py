"""Free Q32, request-20. The observer never prescribes batch or token order."""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS

import cross26_order as c
import trace26 as t
from cross26_order import base,check,digest,private,s,sha
from trace26 import OBS
from free26_sse import read as read_sse,first

HERE=Path(__file__).resolve().parent
I=22
POS=280
REFS={"A":base.Q32+"/native","A2":"tw19-a32-r2.1ZS7mGtE/native",
      "P":"tw22-sm32.h2hqVmGl/candidate","V":"tw26-cv.9PbeK9jV/candidate",
      "M":"tw26-cm.0sA8Nq8d/candidate"}


def render(prompt):
    body=t.render(prompt)
    anchor="        record[\"scores\"].append(dict(flat=first+j,hidden=_digest22(h[j],torch),"
    return t.w.free21.patch(body,sha(body),[
        ("_STEPS26=(826, 827, 828)","_STEPS26=()"),
        (anchor,'''        idx=np.argpartition(z,-2)[-2:]
        idx=sorted((int(i) for i in idx),key=lambda i:(-float(z[i]),i))
        best=[[digest([i]),float(z[i])] for i in idx]
        record["scores"].append(dict(flat=first+j,top=best,hidden=_digest22(h[j],torch),''')])


def setup(helpers,role):
    check(role in ("Aobs","Bobs") and OBS.fc.KEYS[I]=="request-20","scope")
    for f,h in (("trace26.py","02a8482c12a14f36e3bce26fd95580d9bd3807d9ab529d77cd202189b6a4cd92"),
                ("cross26_order.py","6b30cc796fd85fdc43bb484646d87266ae320fb7202bcb78e86d377d3a5b9e3b")):
        check(digest(HERE/f)==h,"source drift "+f)
    ctx=base.setup(helpers,s.Q32,None)
    ctx.arm="A" if role=="Aobs" else "C"
    ctx.prompt=OBS.token_hash(ctx.prompts[I])
    deploy=helpers.parent/"tw26c32"
    observer=render(ctx.prompt)
    doc={k:v for k,v in c.SITE.items() if k=="tw_capture.py" or role=="Bobs"}
    if role=="Bobs":
        ctx.inspector=c.deployment(deploy)
    class Bundle:
        def __truediv__(self,key):
            if key=="tw_observe.py":
                return NS(read_bytes=lambda:observer)
            check(key in doc and digest(deploy/key)==doc[key],"site source")
            return deploy/key
    ctx.rendered=dict(doc,**{"tw_observe.py":sha(observer)})
    ctx.mp=NS(stage=private(ctx.mp.stage,HERE=Bundle()))
    return ctx


def spec(role,length):
    doc=base.spec(role,length)
    if role=="Bobs":
        doc["plugins"][-1]["files"]=[k for k in c.SITE if k!="tw_capture.py"]
    return doc


def expected(ctx,root,role,port):
    hdr,files=private(base.expected,spec=spec,SOURCES=ctx.rendered,__file__=__file__)(ctx,root,role,port)
    env=hdr["plugin_env"]
    check(hdr["simultaneous"] and hdr["plugin_hashes"]==ctx.rendered and
          env["VLLM_PLUGINS"]==ctx.h.BASE+",q38_observe"+(",q38_weave" if role=="Bobs" else "")
          and "Q38_WAVE" not in env and "Q38_LAYOUT" not in env,"intervention")
    hdr.update(probe_only=True,target="request-20",schedule="free")
    return hdr,files


def read_trace(ctx,owner,arm):
    rows,summary=private(t.trace,I=I,POSITION=POS)(ctx,owner,arm)
    folder=owner/("Aobs" if ctx.arm=="A" else "Bobs")/"q38_observe"
    raw=t.w.blob(folder/"sample-0.jsonl")
    check(sha(raw)==arm["summary"]["trace_sha256"]["sample-0.jsonl"],"trace drift")
    points=[(x["step"],v) for line in raw.splitlines()[1:] for x in [json.loads(line)]
            if x["trace26"] for v in x["trace26"]["scores"]]
    check(len(points)==len(rows),"sample count")
    for row,(step,v) in zip(rows,points):
        (k,x),(m,y)=v["top"]
        check(k!=m and t.review.valid(k) and t.review.valid(m) and
              x>=y and math.isfinite(x) and math.isfinite(y) and
              (step,v["flat"])==(row["step"],row["flat"]),"raw top two")
        row.update(top=v["top"],gap=x-y,raw_first=row["choice"]==k)
    return rows,summary


def inspect(ctx,owner,role):
    def workers(root,pins,hits,mode):
        check(pins==ctx.rendered,"site hashes")
        return c.workers(root,c.SITE,hits,mode)
    entry=NS(q64=base.q64,expected=expected)
    svc=NS(closed=OBS.svc.closed,inspect_workers=workers)
    arm=private(OBS.arm,entry=entry,svc=svc)(ctx,owner,role)
    rows,summary=read_trace(ctx,owner,arm)
    result=dict(service=arm["summary"],trace=summary,coverage=None)
    if role=="Bobs":
        direct,missing=c.check_direct(owner/role,arm,ctx.length,ctx.prior,ctx.covered)
        result["coverage"]=dict(direct=direct,missing=missing,
             prior_complete=not missing and direct["unverified_shape_layer_count"]==0)
    request=OBS.fc.KEYS[I]
    payload,ids=read_sse(owner/role/"client"/request,s.Q32)
    check(ids==arm["rows"][I]["ids"],"independent SSE")
    ref={}
    for key,folder in REFS.items():
        req,seq=read_sse(ctx.scope/folder/"client"/request,s.Q32)
        check(req==payload,"frozen payload")
        ref[key]=seq
    summary["against"]={k:first(v,ids) for k,v in ref.items()}
    at=summary["against"]["A"]
    summary["at_native_split"]=rows[at-1] if at else None
    summary["prior_C_split_reproduced"]=bool(at==POS and ids[POS-1]==ref["V"][POS-1]==ref["M"][POS-1])
    summary["raw_non_top1"]=sum(not r["raw_first"] for r in rows)
    return result,arm,rows


def audit(helpers,ctx,role,owner,control):
    report,arm,rows=inspect(ctx,owner,role)
    out=dict(role=role,diagnostic_only=True,formal=False,numerical_gate_passed=False,
             schedule="free",replay_exact=None,**{role:report})
    if control:
        check(role=="Bobs" and control!=owner,"independent arms")
        a,left,x=inspect(setup(helpers,"Aobs"),control,"Aobs")
        pair=OBS.comparison(left,arm,True)
        exact=sum(i["ids"]==j["ids"] for i,j in zip(left["rows"][2:],arm["rows"][2:]))
        change=first(left["rows"][I]["ids"],arm["rows"][I]["ids"])
        focus=change or POS
        out.update(Aobs=a,pair=pair,measured_exact=exact,scan=t.compare(left,arm,x,rows),
                   first_id=change,at_split=[x[focus-1],rows[focus-1]],
                   replay_exact=bool(exact==32 and report["coverage"]["prior_complete"] and
                   all(i["ids"]==j["ids"] for i,j in zip(left["rows"][:2],arm["rows"][:2]))))
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","run","audit"))
    cli.add_argument("role",choices=("Aobs","Bobs"))
    cli.add_argument("--helpers",type=Path,required=True)
    cli.add_argument("--owner",type=Path)
    cli.add_argument("--control",type=Path)
    o=cli.parse_args()
    helpers=o.helpers.resolve(strict=True)
    check(bool(o.owner)==(o.action=="audit") and bool(o.control)==bool(o.owner and o.role=="Bobs"),"owner")
    ctx=setup(helpers,o.role)
    if o.action=="plan":
        plan,_=expected(ctx,Path("/plan")/o.role,o.role,1)
        out=dict(role=o.role,plugins=plan["plugin_hashes"],env=plan["plugin_env"],
                 launcher=plan["launcher_sha"],simultaneous=True,diagnostic_only=True)
    else:
        if o.role=="Bobs":
            c.bind_prior(ctx,helpers.parent)
        if o.action=="run":
            private(base.run,expected=expected)(ctx,o.role)
            raise SystemExit(0)
        out=audit(helpers,ctx,o.role,o.owner.resolve(strict=True),o.control.resolve(strict=True) if o.control else None)
    print(json.dumps(out,sort_keys=True,allow_nan=False))
    if out.get("replay_exact") is False:
        raise SystemExit(2)
