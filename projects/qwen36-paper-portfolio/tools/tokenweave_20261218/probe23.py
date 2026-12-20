"""Paired, freely admitted Q64 first-layer projection diagnostic on real TP4.

Beside first22.py and stack_order64b22.py, after MAIN and software prechecks:
  probe23.py {plan,run,audit} {Aobs,Bobs} --helpers D/pressure02 --frozen FILE
  Bobs also requires --control A_OWNER. Audit also requires --owner OWNER.
No release window or output guidance. Keep all traces on their original host.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from types import SimpleNamespace as NS

import probe23_fx as fx
import stack_order64b22 as wrapper
from stack_order64b22 import ordered as stack
from stack_order22 import base, free, check, digest, private, sha, blob, read, depth

HERE=Path(__file__).resolve().parent
EXTENSION="9b877ddf5bf7c95c86229f90dfcf95f17b8721a73e5dcf166ea80a58166a6152"
OBSERVER="6d2028756ce419c1f59a690455c18c6321623d541d7346c30a516bff29651d2d"
WRAPPER="42e9991912a17bda963bafc2db6e7c5eac074ad662e2d550f06e448afa49ca72"
PRIOR="023cc5e7df5aab47741e411c7199aceb5db3203cd8fd91e3d6fe0792358ae4fe"
FINAL=b"\n_existing23=register\n\ndef register():\n    _existing23()\n    _install23()\n"


def render(source):
    check(digest(free.first.__file__)==free.PROBE,"original observer changed")
    ext=blob(HERE/"probe23_fx.py").replace(b"\r\n",b"\n")
    check(sha(ext)==EXTENSION and Path(fx.__file__).resolve()==HERE/"probe23_fx.py",
          "observation extension")
    body=free.first.render(source)+b"\n"+ext+FINAL
    check(sha(body)==OBSERVER,"observer render drift")
    compile(body,"<tw_observe.probe23>","exec")
    return body


def spec(role,length):
    check(length==65536,"Q64 only")
    plan=base.spec(role,length)
    if role=="Bobs":
        plan["plugins"][-1]["files"]=[k for k in stack.SITE if k!="tw_capture.py"]
    return plan


def stage(ctx,deploy):
    body=render(blob(HERE/"tw_observe.py"))
    ctx.inspector=stack.deployment(deploy)
    ctx.rendered=dict(stack.SITE,**{"tw_observe.py":OBSERVER})
    ctx.prior=None
    class Site:
        def __truediv__(self,key):
            if key=="tw_observe.py":
                return NS(read_bytes=lambda:body)
            check(key in stack.SITE,"unknown dependency")
            return deploy/key
    ctx.mp=NS(stage=private(ctx.mp.stage,HERE=Site()))


def coverage_functions():
    proxy=NS(check_worker=wrapper.supplemental.check_worker,base=stack.stack.base)
    receipts=private(stack.receipts,stack=proxy)
    return (private(stack.bind_prior,blob=wrapper.coverage_file,receipts=receipts),
            private(stack.check_direct,receipts=receipts))


def setup(h,frozen):
    for name,pin in {**stack.PINS,"stack_order64b22.py":WRAPPER}.items():
        check(digest(HERE/name)==pin,"source drift "+name)
    ctx=base.setup(h,65536,frozen)
    root=h.parent
    stage(ctx,root/"tw22stack64")
    check(digest(root/"tw22stack64"/"tw22-sv64-layout.json")==PRIOR,"Q64 prior drift")
    coverage_functions()[0](ctx,root)
    check(ctx.prior["verification_only"] and ctx.prior["verified_direct"]==53184,
          "Q64 prior binding")
    return ctx


def expected(ctx,root,role,port):
    get=private(base.expected,spec=spec,SOURCES=ctx.rendered,__file__=__file__)
    plan,files=get(ctx,root,role,port)
    env=plan["plugin_env"]
    required=ctx.h.BASE+",q38_observe"
    pins={k:ctx.rendered[k] for k in ("tw_observe.py","tw_capture.py")}
    if role=="Bobs":
        required+=",q38_weave"
        pins=ctx.rendered
        check(env["Q38_WEAVE_MODE"]=="measure","candidate activation")
    else:
        check("Q38_WEAVE_DIR" not in env,"candidate in control")
    check(env["VLLM_PLUGINS"]==required and "Q38_WAVE" not in env and
          plan["plugin_hashes"]==pins and plan["simultaneous"] is True and
          env["Q38_OBSERVE_LENGTH"]=="65536","private arm binding")
    plan.update(first_probe=free.PROBE,projection_probe=EXTENSION,free_admission=True,
                stack_verification=ctx.prior if role=="Bobs" else None)
    return plan,files


run=private(base.run,expected=expected)
first_audit=private(free.first.audit,render=render)


def inverse(n):
    """Independent host reconstruction of the pinned three-piece permutation."""
    k=((n+576)//1152)*384
    m=k//12
    chosen=[(n*j+11)//12+r for i in range(2) for j in range(12)
            for r in range(i*m,(i+1)*m)]
    used=set(chosen)
    check(len(used)==2*k and max(used)<n,"invalid host mapping")
    chosen.extend(i for i in range(n) if i not in used)
    return {i:(min(j//k,2),j-min(j//k,2)*k,(k if j<2*k else n-2*k))
            for j,i in enumerate(chosen)}


def targets(layout,candidate):
    out=[]
    seen=set()
    for step,rows in enumerate(layout,1):
        inputs=[r[:3] for r in rows]
        items,n,eligible=fx._plan23(inputs)
        if not items:
            continue
        split=candidate and eligible
        mapping=inverse(n) if split else None
        for r in items:
            if split:
                i,j,m=mapping[r["row"]]
                r.update(piece=i,local=j,length=m)
            else:
                r.update(piece=0,local=r["row"])
            uid=(r["key"],r["pos"])
            check(uid not in seen,"repeated logical row")
            seen.add(uid)
        out.append((step,dict(layout=fx._fingerprint23(inputs),rows=n,split=split),items))
    return out


def projection(root,arm,first):
    candidate=root.name=="Bobs"
    events=targets(arm["layout"],candidate)
    by_prompt={v["prompt"]:k for k,v in first["records"].items()}
    check(len(by_prompt)==34 and events,"prompt coverage")
    trace=root/"q38_projection23"
    paths=[trace/f"rank-{i}.jsonl" for i in range(4)]
    check(not trace.is_symlink() and set(trace.iterdir())==set(paths),"projection inventory")
    pins={}
    records={}
    for rank,path in enumerate(paths):
        samp=root/"q38_observe"/f"sample-{rank}.jsonl"
        check(digest(samp)==arm["summary"]["trace_sha256"][samp.name],"sampler drift")
        original=json.loads(blob(samp).splitlines()[0])
        data=blob(path)
        pins[path.name]=sha(data)
        head,*rows=[json.loads(line) for line in data.splitlines()]
        check(head==dict(original,schema=fx.SCHEMA23,candidate=candidate,anchors=list(fx.ANCHORS23),
                         layer=0) and original["source"]==OBSERVER and len(rows)==len(events),
              "projection source, worker or step count")
        for (step,meta,items),actual in zip(events,rows):
            samples=actual.pop("samples")
            check(actual==meta and len(samples)==len(items),"projection layout")
            for r,got in zip(items,samples):
                x,o,y=[got.pop(k) for k in ("input","before","after")]
                check(all(re.fullmatch("[0-9a-f]{64}",v) for v in (x,o,y)),"row digest")
                n=got["length"]
                check(type(n) is int and (meta["split"] or meta["rows"]<=n<=8064)
                      and got==dict(r,length=n),"wrong logical row or shard")
                key=by_prompt[r["key"]]
                uid=(key,r["pos"])
                loc=dict(step=step,slot=r["slot"],row=r["row"],start=r["start"],q=r["q"],
                         total=meta["rows"],split=meta["split"],length=n,piece=r["piece"],
                         local=r["local"])
                if rank==0:
                    check(uid not in records,"repeated projection")
                    records[uid]=dict(loc=loc,inputs=[],local_sums=[],reduced=y)
                entry=records[uid]
                check(entry["loc"]==loc and entry["reduced"]==y
                      and len(entry["inputs"])==rank,"rank order or all-reduce mismatch")
                entry["inputs"].append(x)
                entry["local_sums"].append(o)
    for key,v in first["records"].items():
        start=v["history"][0][0]
        check(all((key,pos) in records for pos in fx.ANCHORS23 if pos>=start)
              and (key,65535) in records,"incomplete prefill observation")
    direct=sum(r["loc"]["split"] for r in records.values())
    check((direct>0)==candidate,"expected actual split hits only for B")
    return dict(observed_frames=len(events),logical_anchors=len(records),
                observed_split_anchors=direct,observed_native_anchors=len(records)-direct,
                projection_trace_sha256=pins),records


def inspect(ctx,owner,role):
    def workers(root,pins,hits,mode):
        check(mode=="measure" and pins==ctx.rendered,"unqualified projection candidate")
        return ctx.inspector.inspect_workers(root,stack.SITE,hits,mode)
    entry=NS(q64=base.q64,expected=expected,VARIANT=stack.STACK)
    svc=NS(closed=free.obs.svc.closed,inspect_workers=workers)
    read_arm=private(free.obs.arm,entry=entry,svc=svc)
    arm=private(depth.audit,entry=entry,bind_arm=lambda ctx:read_arm)(ctx,owner,role)
    root=owner/role
    check(not (root/"q38_wave").exists(),"ordered admission not permitted")
    initial=first_audit(root,arm)
    info,records=projection(root,arm,initial)
    arm["summary"].update(projection=info,first_trace_sha256=initial["trace_sha256"])
    if role=="Bobs":
        direct,missing=coverage_functions()[1](root,arm,65536,ctx.prior,ctx.covered)
        arm["summary"].update(vtc22=direct,uncovered_rows=missing)
    return arm,initial,records


def signature(loc):
    # K=64 is a hypothesis specific to the last TP4 trials. Never use it to
    # issue numeric approval or assert the cause of an emitted token.
    n=loc["length"]
    row=loc["local"]
    span=((1280*n+191)//192)*64
    boundaries=[(i//3)*1280*n+(i%3)*span for i in range(13)]
    return [[z,max(0,lo-row*5120),min(5120,hi-row*5120)]
            for z,(lo,hi) in enumerate(zip(boundaries,boundaries[1:]))
            if max(lo,row*5120)<min(hi,(row+1)*5120)]


def contrast(a,b):
    def same(k):
        return a[k]==b[k]
    x,o,y=map(same,("inputs","local_sums","reduced"))
    label=("input" if not x else "local_projection" if not o
           else "all_reduce" if not y else "equal")
    locs=[a["loc"],b["loc"]]
    return dict(first_observed=label,same_input=x,same_local=o,same_reduced=y,
                changed_input_ranks=sum(j!=k for j,k in zip(a["inputs"],b["inputs"])),
                changed_local_ranks=sum(j!=k for j,k in zip(a["local_sums"],b["local_sums"])),
                placement=locs,conditional_k64=[signature(loc) for loc in locs])


def compare(left,right):
    a,x,u=left
    b,y,v=right
    http=free.obs.comparison(a,b,True)
    startup=free.first.compare(x,y)
    check(set(startup["first_mismatch_keys"])==
          {k for k,d in http["differences"].items() if d["first_difference"]==1},
          "first choice and SSE disagree")
    counts,ends,paths,examples=Counter(),Counter(),Counter(),{}
    for key in free.obs.fc.KEYS[2:]:
        seq={}
        for pos in fx.ANCHORS23:
            uid=(key,pos)
            check((uid in u)==(uid in v),"APC row coverage")
            if uid in u:
                r=contrast(u[uid],v[uid])
                seq[pos]=r
                counts[r["first_observed"]]+=1
                if r["same_local"] and not r["same_reduced"]:
                    paths[("same" if r["conditional_k64"][0]==r["conditional_k64"][1]
                           else "different")+"_k64_zone_after_identical_local"]+=1
        check(65535 in seq,"missing last row")
        ends[seq[65535]["first_observed"]]+=1
        early=next((p for p,r in seq.items() if r["first_observed"]!="equal"),None)
        ar=next((p for p,r in seq.items() if r["same_local"] and not r["same_reduced"]),None)
        if key in http["differences"] or key in ("request-01","request-04","request-23"):
            examples[key]=dict(first_token=key in startup["first_mismatch_keys"],
                               first_sampled_difference=early,first_same_local_ar_difference=ar,
                               rows={str(p):seq[p] for p in (early,ar,65408,65535) if p in seq})
    return dict(full=http,initial=startup,projection=dict(
        measured_anchor_counts=counts,final_row_counts=ends,zone_contrasts=paths,
        details=examples,logical_positions_zero_based=True,sparse_anchors_only=True))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run","audit"))
    parser.add_argument("role",choices=("Aobs","Bobs"))
    parser.add_argument("--helpers",required=True,type=Path)
    parser.add_argument("--frozen",required=True,type=Path)
    parser.add_argument("--control",type=Path)
    parser.add_argument("--owner",type=Path)
    opt=parser.parse_args()
    check((opt.action=="audit")==bool(opt.owner) and (opt.role=="Bobs")==bool(opt.control),
          "owner or control argument")
    ctx=setup(opt.helpers.resolve(strict=True),opt.frozen.resolve(strict=True))
    prior=inspect(ctx,opt.control.resolve(strict=True),"Aobs") if opt.control else None
    if opt.action=="run":
        run(ctx,opt.role)
        return
    out=dict(free_admission=True,causal_attribution=False,formal_performance=False,
             numerical_gate_passed=False,anchors=list(fx.ANCHORS23),layer=0,
             observer_sha256=OBSERVER,prior=ctx.prior)
    if opt.action=="plan":
        plan,_=expected(ctx,Path("/plan")/opt.role,opt.role,1)
        check(base.q64.sha_env(ctx.env)==ctx.env_sha,"base env")
        out.update(plan_only=True,role=opt.role,files=plan["plugin_hashes"],env=plan["plugin_env"],
                   launcher_sha=plan["launcher_sha"])
    else:
        live=inspect(ctx,opt.owner.resolve(strict=True),opt.role)
        out[opt.role]=live[0]["summary"]
        if prior:
            out.update(Aobs=prior[0]["summary"],**compare(prior,live))
    print(json.dumps(out,sort_keys=True,allow_nan=False))
    if "full" in out and (out["full"]["measured_exact"]!=32 or out["full"]["warm_exact"]!=2
            or out["Bobs"]["uncovered_rows"] or out["Bobs"]["vtc22"]["unverified_shape_layer_count"]):
        raise SystemExit(2)


if __name__=="__main__":
    main()
