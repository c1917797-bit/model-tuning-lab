"""Continuous first-layer GDN replay for the two original Q64 native orders.

No output tokens or previous states are supplied to workers. Each branch
starts at zero and consumes its own FP32 state through all eleven segments.
Q/K/V and causal convolution are independent between A and R and shared
read-only between policies within one order. Only BA projection can change.
"""
import argparse
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path

import conv24
import device24
import manifest24
import row25
from row25 import base,strict24,digest,check,private

HERE=Path(__file__).resolve().parent
MODES=("native","roll4","ceil4")
SIDES=("A","R")
GROUP=("request-28","request-25")
EXTRA=("request-15","request-30")
KEYS=("ba","g","beta","initial","fla_out","final")
UP=("norm_in","qkv","z","a","b","q","k","v","conv_out_state")
FOCUS=("request-28",49280,1)
COL=14
INDEX=51949-49280
LOCAL_HEAD=COL-12
PARENT="dbaa70fe0f02c1e97b9207ab26b9ece5054954033b9e47f04e9b77b5050fc18c"


def plan(h,f,extended=False):
    check(h==HERE.parent/"pressure02" and f==HERE.parent/"natural-q64.QArrOr70"/"private"/"frozen.json"
          and digest(f)==base.FROZEN,"unbound input")
    parent=HERE/"device24-plan.json"
    cfg=base.load_plan(parent,PARENT)
    keys=GROUP+EXTRA if extended else GROUP
    cfg["rows"]=[row for key in keys for row in cfg["rows"] if row["key"]==key]
    for key in keys:
        cuts=[r for r in cfg["rows"] if r["key"]==key]
        cursor=0
        for r in cuts:
            check(r["start"]==cursor and r["index"]==base.comp.st.prev.KEYS.index(key),"prompt order")
            cursor+=r["q"]
        check(cursor==65536 and len(cuts)==11,"incomplete prompt")
    target,=[r for r in cfg["rows"] if (r["key"],r["start"])==FOCUS[:2]]
    check(target["loc"]==[[20,7188],[18,7186]] and target["q"]==7168,"target geometry")
    cfg["sources"].update({k:digest(HERE/k) for k in (
        "gate25.py","gate25_owner.sh","row25.py","scalar25.py","slot24.py",
        "strict24.py","manifest24.py","q64_audit.py")})
    cfg.update(keys=list(keys),arms=list(MODES),sides=list(SIDES),parent_device=digest(parent),
               controls=list(strict24.REFERENCE),comparison=strict24.COMPARISON,
               fixed="native QKVZ and convolution per order, own FP32 state per policy",
               focus=[*FOCUS,INDEX,COL],formal=False)
    return dict(cfg,pin=base.identity(cfg))


def remap(t,m,norm,geometry):
    dest,height,shift=geometry
    n=len(norm)
    frame=norm.new_zeros((height,5120))
    y=frame[dest:dest+n]
    if shift:
        y[:shift].copy_(norm[-shift:])
        y[shift:].copy_(norm[:-shift])
    else:
        y.copy_(norm)
    out=m.gemm(frame,m.weights["ba"],None)[dest:dest+n]
    return t.cat((out[shift:],out[:shift]),dim=0) if shift else out.contiguous()


def host(t,values,n):
    shapes={"ba":(n,24),"g":(n,12),"beta":(n,12),"fla_out":(n,12,128),
            "initial":(12,128,128),"final":(12,128,128)}
    heads={}
    hashes={}
    for k in KEYS:
        x=values[k].detach().cpu().contiguous()
        expected=t.float32 if k in ("g","initial","final") else t.bfloat16
        check(x.dtype==expected and tuple(x.shape)==shapes[k] and bool(t.isfinite(x).all()),
              "GDN ABI "+k+" "+str((tuple(x.shape),x.dtype)))
        hashes[k]=sha256(memoryview(x.view(t.uint8).numpy()).cast("B")).hexdigest()
        heads[k]=x.view(t.int32 if expected==t.float32 else t.int16)
    return hashes,heads


def compare(x,y,key):
    mask=x!=y
    count=int(mask.sum())
    if not count:
        return dict(values=0,heads=[],first=None)
    axis=0 if key in ("initial","final") else 1
    per=mask.movedim(axis,0).reshape(mask.shape[axis],-1)
    head=per.any(dim=1).nonzero().flatten().tolist()
    return dict(values=count,heads=head,first=mask.nonzero()[0].tolist())


def differences(records,sides):
    """Integer views preserve signed zero and exact BF16/FP32 comparisons."""
    a=records["A"]["native"]
    r=records["R"]["native"]
    def key(side,mode,k):
        return sides[side]["arms"][mode]["hashes"][k]
    delta={}
    for k in KEYS:
        if key("A","native",k)==key("R","native",k):
            delta[k]=dict(values=0,heads=[],first=None)
        else:
            delta[k]=compare(a[k],r[k],k)
    candidates={}
    for mode in MODES[1:]:
        left,right=(records[side][mode] for side in SIDES)
        changed={}
        for k in KEYS:
            if all(key(s,mode,k) in (key("A","native",k),key("R","native",k)) for s in SIDES):
                changed[k]=dict(unexpected=0,neither=0)
                continue
            upstream=a[k]!=r[k]
            changed[k]=dict(unexpected=int(((~upstream)&((left[k]!=a[k])|(right[k]!=r[k]))).sum()),
                            neither=int((((left[k]!=a[k])&(left[k]!=r[k]))|
                                         ((right[k]!=a[k])&(right[k]!=r[k]))).sum()))
        candidates[mode]=changed
    return dict(native=delta,changes=candidates)


def probe(t,m,weights,row,prompt,previous):
    from vllm_ascend.ops.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata
    gdn=conv24._native()
    kernel=gdn._get_fla_gdn_prefill_op()
    check(kernel is not None,"missing native FLA")
    start,n=row["start"],row["q"]
    check((start==0)==(previous is None),"history start")
    sides={}
    current={}
    parts={}
    for side,(d,total) in zip(SIDES,row["loc"]):
        z=m.project(prompt[start:start+n],offset=d,total=total)
        norm=z["norm_in"].contiguous()
        qkv=z["qkv"].contiguous()
        prior=previous[side] if previous is not None else None
        conv=conv24.replay(qkv,z["b"].contiguous(),z["a"].contiguous(),
                           None if prior is None else prior["conv"],weights)
        upper={k:base.snap(t,z[k]) for k in ("norm_in","qkv","z","a","b")}
        for k in ("q","k","v"):
            upper[k]=base.snap(t,conv[k][0])
        upper["conv_out_state"]=base.snap(t,conv["conv_out_state"])
        conv_input=None if prior is None else base.snap(t,prior["conv"])
        current[side]={"conv":conv["conv_out_state"]}
        meta=_build_non_spec_chunked_prefill_metadata(
            None,t.tensor([0,n],device="cpu",dtype=t.int64),qkv.device,build_device_metadata=False)
        parts[side]={}
        arms={}
        for mode in MODES:
            geometry=row25.policy(mode,d,total,n)
            if mode=="native":
                ba=z["ba"].contiguous()
                g,beta=conv["g"],conv["beta"]
            else:
                ba=remap(t,m,norm,geometry)
                g,beta=gdn.DeviceOperator.fused_gdn_gating(
                    weights.A_log,ba[:,12:].contiguous(),ba[:,:12].contiguous(),weights.dt_bias)
            seed=(prior[mode] if prior is not None else
                  t.zeros((1,12,128,128),device=qkv.device,dtype=t.float32))
            out,last=gdn.DeviceOperator.fla_gdn_prefill(
                q=conv["q"],k=conv["k"],v=conv["v"],g=g,beta=beta,
                initial_state=seed.clone(),scale=128**-0.5,prebuilt_meta=meta,fused_fwd=kernel)
            values=dict(ba=ba,g=g[0],beta=beta[0],initial=seed[0],fla_out=out[0],final=last[0])
            result,parts[side][mode]=host(t,values,n)
            current[side][mode]=last.clone()
            arms[mode]=dict(geometry=list(geometry),hashes=result)
        sides[side]=dict(upper=upper,conv_in=conv_input,arms=arms)
        del z,conv,norm,qkv
    return dict(row=row,sides=sides,delta=differences(parts,sides)),current

def classify(arms,delta,policy):
    x,y=(arms[s]["arms"][policy]["hashes"] for s in SIDES)
    a,r=(arms[s]["arms"]["native"]["hashes"] for s in SIDES)
    touched=[arms[s]["arms"][policy]["geometry"]!=arms[s]["arms"]["native"]["geometry"]
             for s in SIDES]
    checks=delta["changes"][policy] if policy!="native" else {}
    altered=[k for k in KEYS if a[k]!=x[k] or r[k]!=y[k]]
    collateral=[k for k in KEYS if ((a[k]==r[k] and k in altered) or
                checks.get(k,{}).get("unexpected",0) or checks.get(k,{}).get("neither",0))]
    return dict(stable=x==y,matches_both=x==a and y==r,converged_A=x==y==a,
                converged_R=x==y==r,match_A=x==a,match_R=y==r,
                touched=any(touched),changed=bool(altered),changed_fields=altered,
                spill=bool(collateral),collateral=collateral,
                propagated_without_current_change=("ba" not in altered and bool(altered)),
                ba_stable=x["ba"]==y["ba"],out_stable=x["fla_out"]==y["fla_out"],
                final_stable=x["final"]==y["final"])


def locality(key,start,rank,delta):
    if key not in GROUP:
        return None
    d=delta["native"]
    if key=="request-25" or rank!=1 or start<FOCUS[1]:
        return not any(x["values"] for x in d.values())
    if start==FOCUS[1]:
        if d["ba"]!=dict(values=1,heads=[COL],first=[INDEX,COL]):
            return False
        if d["g"]!=dict(values=1,heads=[LOCAL_HEAD],first=[INDEX,LOCAL_HEAD]):
            return False
        if d["beta"]["values"] or d["initial"]["values"]:
            return False
        if d["fla_out"]["first"] is None or d["fla_out"]["first"][0]<INDEX:
            return False
        if not (d["fla_out"]["values"] and d["final"]["values"]):
            return False
    elif any(d[k]["values"] for k in ("ba","g","beta")):
        return False
    return all(set(d[k]["heads"])<={LOCAL_HEAD} for k in ("initial","fla_out","final"))


def audit_row(event,rank,logs,cmp,prior):
    row=event["row"]
    key,start,n=row["key"],row["start"],row["q"]
    sides=event["sides"]
    check(set(sides)==set(SIDES) and (prior is None)==(start==0),"native arm or carry start")
    for j,side in enumerate(SIDES):
        item=sides[side]
        trace=logs[side][key,start]
        data=trace["data"]
        path=cmp["requests"][key]["ranks"][rank]["paths"][j]
        loc=next(x for x in path if x["start"]==start)
        d,total=row["loc"][j]
        check((trace["q"],trace["offset"])==(n,d) and
              (loc["offset"],loc["total"],loc["q"])==(d,total,n),"order geometry")
        strict24.hashes(item["upper"],UP)
        check(set(item["arms"])==set(MODES),"policies")
        if prior is not None:
            check(prior["row"]["start"]+prior["row"]["q"]==start and
                  prior["sides"][side]["upper"]["conv_out_state"]==
                  item["conv_in"]==data["conv_in_state"]["sha"],"convolution carry")
        else:
            check(item["conv_in"] is None,"unexpected initial convolution")
        for mode in MODES:
            point=item["arms"][mode]
            strict24.hashes(point["hashes"],KEYS)
            check(point["geometry"]==list(row25.policy(mode,d,total,n)),"placement")
            if prior is not None:
                check(point["hashes"]["initial"]==
                      prior["sides"][side]["arms"][mode]["hashes"]["final"],"FLA carry")
            else:
                check(point["hashes"]["initial"]==sha256(bytes(12*128*128*4)).hexdigest(),
                      "initial state")
        service={**item["upper"],**item["arms"]["native"]["hashes"]}
        check(all(value==data[k]["sha"] for k,value in service.items()),"native endpoint")
        for k,v in (("initial","kernel_initial"),("qkv","conv_input"),
                    ("final","written"),("fla_out","core")):
            check(data[k]==data[v],"service transfer")
    check(sides["A"]["upper"]["norm_in"]==sides["R"]["upper"]["norm_in"],"different norm")
    if key in GROUP:
        check(all(sides["A"]["upper"][k]==sides["R"]["upper"][k] for k in
                  ("qkv","z","q","k","v","conv_out_state")),"QKVZ control drift")
    delta=event["delta"]
    check(set(delta["native"])==set(KEYS) and set(delta["changes"])==set(MODES[1:]),
          "delta inventory")
    for k in KEYS:
        diff=delta["native"][k]
        x,y=(sides[s]["arms"]["native"]["hashes"][k] for s in SIDES)
        check((x==y)==(diff["values"]==0)==(diff["heads"]==[])==(diff["first"] is None)
              and 0<=diff["values"],"native changes")
        for mode in MODES[1:]:
            status=delta["changes"][mode][k]
            check(set(status)=={"unexpected","neither"} and
                  0<=status["unexpected"]<=status["neither"],"unexpected change inventory")
    states={mode:classify(sides,delta,mode) for mode in MODES}
    return dict(key=key,start=start,rank=rank,policies=states,delta=delta,
                localized=locality(key,start,rank,delta))


def audit(opt):
    cfg=base.load_plan(opt.plan,opt.pin)
    strict24.q64_audit.closed(opt.out.parent)
    files=manifest24.inventory(opt.out.parent,opt.receipt)
    paths={opt.out/f"rank-{i}.jsonl" for i in range(4)}
    check(opt.out.name=="results" and set(opt.out.iterdir())==paths and paths<=files,"rank files")
    references=[HERE/f"tw24-{k}-audit.json" for k in ("a2","r2")]
    comparison=HERE/"tw24-compare.json"
    check(tuple(map(digest,references))==strict24.REFERENCE and
          digest(comparison)==strict24.COMPARISON,"A/R controls")
    cmp=json.loads(comparison.read_bytes())
    docs=[json.loads(path.read_bytes()) for path in references]
    check(cmp["reproduced_both"] and all(d["reproduced"] and all(d["gates"].values()) for d in docs)
          and [d["prior_order"] for d in docs]==cfg["preceding_owners"] and
          cfg["weights"]==conv24.manifest(),"unverified service")
    info=base.emb._ranges(base.emb.MODEL)
    entries=[]
    workers=set()
    bindings=[]
    traces={}
    for rank in range(4):
        path=opt.out/f"rank-{rank}.jsonl"
        traces[path.name]=digest(path)
        head,*records=map(json.loads,path.read_bytes().splitlines())
        strict24.worker(head,rank,opt.pin,strict24.weight_hashes(info,rank))
        workers.add(head["worker"])
        bindings.append(head["native"])
        check(bindings[-1]==bindings[0] and strict24.valid(head["native"]["causal_sha256"])
              and [e["row"] for e in records]==cfg["rows"],"worker coverage")
        logs=strict24.traces(docs,rank)
        history={}
        for event in records:
            key=event["row"]["key"]
            entries.append(audit_row(event,rank,logs,cmp,history.get(key)))
            history[key]=event
    check(len(workers)==4 and len(entries)==4*11*len(cfg["keys"]),"coverage")
    summary={}
    for key in ["all"]+cfg["keys"]:
        selected=[e for e in entries if key=="all" or e["key"]==key]
        summary[key]={}
        for mode in MODES:
            counts=Counter()
            for e in selected:
                counts.update({k:int(v) for k,v in e["policies"][mode].items() if type(v) is bool})
            summary[key][mode]=dict(counts,segments=len(selected))
    control=all(e["localized"] is True for e in entries if e["key"] in GROUP)
    target,=[e for e in entries if (e["key"],e["start"],e["rank"])==FOCUS]
    check(all(target["policies"][m]["touched"] for m in MODES[1:]),"missing probe")
    return dict(pin=opt.pin,receipt=opt.receipt,owner=opt.out.parent.name,source=digest(__file__),
                traces=traces,native=bindings[0],controls=strict24.REFERENCE,summary=summary,
                target=target,all_native_endpoints=True,observed_locality=control,rows=entries,
                formal=False,numerical_gate_passed=False,token_causation=False,
                limitations=["First-layer BA and native FLA only", "Other physical rows are zero",
                             "Shared immutable QKV within a placement", "No decoder or HTTP claim"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","run","check","audit"))
    for name in ("helpers","plan","frozen","out"):
        cli.add_argument("--"+name,type=lambda s:Path(s).resolve(strict=True))
    cli.add_argument("--pin")
    cli.add_argument("--receipt")
    cli.add_argument("--all",action="store_true")
    opt=cli.parse_args()
    if opt.action=="run":
        conv24.native_identity=device24.identify
        private(base.run,probe=probe)(opt.plan,opt.pin,opt.frozen,opt.out)
    elif opt.action=="check":
        base.load_plan(opt.plan,opt.pin)
    else:
        doc=plan(opt.helpers,opt.frozen,opt.all) if opt.action=="plan" else audit(opt)
        print(json.dumps(doc,sort_keys=True,allow_nan=False))
